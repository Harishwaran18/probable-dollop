"""Command line interface: ``knee-mri <command> [options]``.

The pipeline is a straight line and every step is independently runnable::

    knee-mri synth    # write phantom studies
    knee-mri prepare  # normalise + cache them
    knee-mri train    # fit the model
    knee-mri evaluate # per-finding metrics
    knee-mri predict  # submission.csv
    knee-mri serve    # interactive demo UI

``knee-mri demo`` runs all of the above in one go.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from knee_mri import __version__
from knee_mri.config import Config
from knee_mri.utils import get_logger, write_json

LOGGER = get_logger(__name__)

DEFAULT_CONFIG = "configs/default.yaml"
QUICK_CONFIG = "configs/quick.yaml"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--quiet", action="store_true", help="only print warnings and errors")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knee-mri",
        description="Multi-label knee MRI abnormality detection - open-source prototype.",
    )
    parser.add_argument("--version", action="version", version=f"knee-mri {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    synth = sub.add_parser("synth", help="generate synthetic phantom studies")
    synth.add_argument("--out", default="data/synthetic")
    synth.add_argument("--studies", type=int, default=200)
    synth.add_argument("--slices", type=int, default=20)
    synth.add_argument("--size", type=int, default=96)
    synth.add_argument("--seed", type=int, default=0)
    synth.add_argument("--preview", type=int, default=4, help="studies in preview.png (0 = skip)")
    _add_common(synth)

    prepare = sub.add_parser("prepare", help="normalise studies into the training cache")
    prepare.add_argument("--data", default="data/synthetic")
    prepare.add_argument("--cache", default="data/cache")
    prepare.add_argument("--image-size", type=int, default=64)
    prepare.add_argument("--slices", type=int, default=16)
    prepare.add_argument("--limit", type=int, default=None)
    prepare.add_argument("--overwrite", action="store_true")
    prepare.add_argument("--workers", type=int, default=0, help="parallel decoders (0 = serial)")
    prepare.add_argument(
        "--no-compress", action="store_true", help="store volumes as .npy (mmap-able, larger)"
    )
    _add_common(prepare)

    train = sub.add_parser("train", help="train the multi-label model")
    train.add_argument("--config", default=DEFAULT_CONFIG)
    train.add_argument("--cache", default=None, help="override data.cache_dir")
    train.add_argument("--out", default=None, help="override train.out_dir")
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--lr", type=float, default=None)
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--backbone", default=None, help="scratch | resnet18 | efficientnet_b0 | ...")
    train.add_argument("--pretrained", action="store_true", help="load ImageNet weights")
    train.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:1 | mps")
    train.add_argument("--amp-dtype", default=None, help="auto | bf16 | fp16 | fp32")
    train.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    train.add_argument("--accum", type=int, default=None, help="gradient accumulation steps")
    train.add_argument("--workers", type=int, default=None, help="dataloader workers (-1 = one per core)")
    train.add_argument("--compile", action="store_true", help="wrap the model in torch.compile")
    train.add_argument("--ema-decay", type=float, default=None, help="weight EMA decay (0 disables)")
    train.add_argument("--no-tf32", action="store_true", help="keep fp32 matmuls exact on CUDA")
    train.add_argument("--mmap", action="store_true", help="memory-map the cache instead of copying")
    train.add_argument("--distributed", action="store_true", help="multi-GPU DDP (launch with torchrun)")
    train.add_argument("--resume", action="store_true", help="continue from last.pt in --out")
    _add_common(train)

    cv = sub.add_parser("cv", help="k-fold training, out-of-fold thresholds, ensembled submission")
    cv.add_argument("--config", default=DEFAULT_CONFIG)
    cv.add_argument("--cache", default=None, help="override data.cache_dir")
    cv.add_argument("--out", default="runs/cv")
    cv.add_argument("--folds", type=int, default=5)
    cv.add_argument("--epochs", type=int, default=None)
    cv.add_argument("--batch-size", type=int, default=None)
    cv.add_argument("--lr", type=float, default=None)
    cv.add_argument("--backbone", default=None, help="scratch | resnet18 | efficientnet_b0 | ...")
    cv.add_argument("--pretrained", action="store_true", help="load ImageNet weights")
    cv.add_argument("--tta", type=int, default=None, help="test-time augmentation views")
    cv.add_argument("--no-test", action="store_true", help="skip the ensemble test prediction")
    cv.add_argument("--seed", type=int, default=None)
    cv.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:1 | mps")
    cv.add_argument("--workers", type=int, default=None, help="dataloader workers (-1 = one per core)")
    _add_common(cv)

    evaluate = sub.add_parser("evaluate", help="score a checkpoint on a cache split")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--cache", default="data/cache")
    evaluate.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    evaluate.add_argument("--out", default=None, help="where to write metrics JSON")
    evaluate.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:1 | mps")
    _add_common(evaluate)

    predict = sub.add_parser("predict", help="write a submission for raw studies or a cache")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--input", default=None, help="study dir or dataset root (omit with --cache)")
    predict.add_argument("--out", default="submission.csv")
    predict.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:1 | mps")
    predict.add_argument("--wide", action="store_true", help="one column per finding")
    predict.add_argument("--cache", default=None, help="score this cache split instead of --input")
    predict.add_argument("--split", default="test")
    predict.add_argument("--thresholds", default=None, help="metrics JSON with per-label thresholds")
    predict.add_argument("--explain", default=None, help="directory for attention/Grad-CAM figures")
    predict.add_argument("--batch-size", type=int, default=8)
    _add_common(predict)

    demo = sub.add_parser("demo", help="run the whole pipeline end to end")
    demo.add_argument("--workdir", default="artifacts/demo")
    demo.add_argument("--studies", type=int, default=200)
    demo.add_argument("--epochs", type=int, default=None)
    demo.add_argument("--quick", action="store_true", help="small/fast configuration")
    demo.add_argument("--seed", type=int, default=0)
    _add_common(demo)

    serve = sub.add_parser("serve", help="start the interactive demo web app")
    serve.add_argument("--checkpoint", default=None, help="defaults to <cache>/../runs/best.pt")
    serve.add_argument("--cache", default="data/cache")
    serve.add_argument("--data", default=None, help="dataset root holding studies/ (default: <cache>/../synthetic)")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=12000)
    _add_common(serve)

    info = sub.add_parser("info", help="summarise a dataset or cache directory")
    info.add_argument("--data", default=None)
    info.add_argument("--cache", default=None)
    _add_common(info)

    doctor = sub.add_parser("doctor", help="report hardware, precision and cache readiness")
    doctor.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:1 | mps")
    doctor.add_argument("--cache", default="data/cache")
    doctor.add_argument("--backbone", default="scratch")
    doctor.add_argument("--no-tf32", action="store_true")
    _add_common(doctor)

    bench = sub.add_parser("bench", help="measure studies/s and memory for a configuration")
    bench.add_argument("--config", default=DEFAULT_CONFIG)
    bench.add_argument("--cache", default=None, help="use an existing cache instead of phantoms")
    bench.add_argument("--device", default=None)
    bench.add_argument("--backbone", default=None)
    bench.add_argument("--pretrained", action="store_true")
    bench.add_argument("--batch-size", type=int, default=None)
    bench.add_argument("--workers", type=int, default=None)
    bench.add_argument("--mmap", action="store_true", help="memory-map an uncompressed cache")
    bench.add_argument("--steps", type=int, default=6)
    bench.add_argument("--warmup", type=int, default=2)
    bench.add_argument("--out", default="artifacts/bench.json")
    _add_common(bench)

    export = sub.add_parser("export", help="export a checkpoint to ONNX or TorchScript")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--out", default=None, help="defaults to <checkpoint dir>/model.onnx")
    export.add_argument("--format", default="onnx", choices=["onnx", "torchscript"])
    export.add_argument("--opset", type=int, default=17)
    export.add_argument("--image-size", type=int, default=None)
    export.add_argument("--slices", type=int, default=None)
    export.add_argument("--verify", action="store_true", help="compare against ONNX Runtime")
    _add_common(export)

    convert = sub.add_parser("convert", help="convert a DICOM tree into the NIfTI layout")
    convert.add_argument("--dicom-root", required=True)
    convert.add_argument("--out", required=True)
    convert.add_argument("--labels", default=None, help="labels.csv to filter/copy")
    convert.add_argument("--max-studies", type=int, default=None)
    _add_common(convert)

    return parser


# --------------------------------------------------------------------------- commands


def cmd_synth(args) -> int:
    from knee_mri.synthetic import SynthConfig, generate_dataset, save_preview

    config = SynthConfig(
        num_studies=args.studies, num_slices=args.slices, size=args.size, seed=args.seed
    )
    labels = generate_dataset(args.out, config)
    if args.preview:
        path = save_preview(args.out, Path(args.out) / "preview.png", num_studies=args.preview)
        LOGGER.info("preview: %s", path)
    print(f"wrote {len(labels)} studies to {args.out}")
    print(labels[list(labels.columns[1:])].mean().round(3).to_string())
    return 0


def cmd_prepare(args) -> int:
    from knee_mri.preprocess import build_cache

    index = build_cache(
        args.data,
        args.cache,
        image_size=args.image_size,
        num_slices=args.slices,
        overwrite=args.overwrite,
        limit=args.limit,
        workers=args.workers,
        compress=not args.no_compress,
    )
    print(f"cached {len(index)} studies -> {args.cache}")
    print(index["split"].value_counts().to_string())
    return 0


def cmd_doctor(args) -> int:
    from knee_mri.device import amp_policy, describe, resolve_device, suggest_batch_size
    from knee_mri.nvidia import configure_cuda
    from knee_mri.preprocess import load_cache_index

    device = resolve_device(args.device)
    info = describe(device)
    flags = configure_cuda(device, tf32=not args.no_tf32)
    policy = amp_policy(device, True, "auto")
    print("hardware")
    for key in ("device", "gpu", "vram_gb", "capability", "bf16", "device_count", "torch", "threads"):
        if key in info:
            print(f"  {key:14s} {info[key]}")
    if flags["cuda"]:
        print("cuda")
        print(f"  toolkit        {flags['cuda_version']} | cuDNN {flags['cudnn_version']}")
        print(f"  tf32           {flags['tf32']} (fp32 matmuls on tensor cores)")
        print(f"  cudnn autotune {flags['cudnn_benchmark']}")
    print("training")
    print(f"  precision      {'bf16 (no scaler)' if policy.dtype is torch.bfloat16 else 'fp16 + scaler' if policy.enabled else 'fp32'}")
    print(f"  batch size     {suggest_batch_size(device, 64, 16, args.backbone)} (estimate for 64px, 16 slices, {args.backbone})")

    optional = {}
    for module in ("torchvision", "SimpleITK", "nibabel", "pydicom", "matplotlib", "fastapi", "uvicorn"):
        try:
            __import__(module)
            optional[module] = "ok"
        except Exception:  # pragma: no cover - depends on the environment
            optional[module] = "missing"
    print("optional packages")
    for name, state in optional.items():
        print(f"  {name:14s} {state}")

    cache = Path(args.cache)
    print("cache")
    try:
        index = load_cache_index(cache)
    except (FileNotFoundError, ValueError) as error:
        print(f"  {cache}: not usable ({error})")
        return 0
    sizes = list(cache.glob("*.npz"))
    total_mb = sum(path.stat().st_size for path in sizes) / 1024**2
    print(f"  {cache}: {len(index)} studies, {len(sizes)} shards, {total_mb:.0f} MB")
    if "split" in index:
        for split, count in index["split"].value_counts().items():
            print(f"  {split:14s} {count}")
    return 0


def cmd_bench(args) -> int:
    from knee_mri.bench import benchmark

    config = Config.load(args.config)
    config = config.override(
        data__cache_dir=args.cache,
        data__num_workers=args.workers,
        train__device=args.device,
        train__batch_size=args.batch_size,
        model__backbone=args.backbone,
        model__pretrained=True if args.pretrained else None,
        data__mmap=True if args.mmap else None,
    )
    result = benchmark(config, cache_dir=args.cache, steps=args.steps, warmup=args.warmup)
    write_json(args.out, result)
    print(
        f"{result['backbone']} | {result['device']} | {result['precision']} | "
        f"batch {result['batch_size']}"
    )
    print(
        f"{result['studies_per_second']:.2f} studies/s | "
        f"{result['seconds_per_step']:.3f}s per step | "
        f"{result['epoch_seconds']:.1f}s per epoch of {result['train_studies']} studies"
    )
    if result["peak_memory_gb"]:
        print(f"peak GPU memory {result['peak_memory_gb']:.2f} GB")
    print(f"written: {args.out}")
    return 0


def cmd_export(args) -> int:
    from knee_mri.export import (
        checkpoint_shapes,
        export_onnx,
        export_torchscript,
        tensorrt_command,
    )

    checkpoint = Path(args.checkpoint)
    image_size, num_slices = checkpoint_shapes(checkpoint, args.image_size, args.slices)
    out = Path(args.out) if args.out else checkpoint.parent / (
        "model.onnx" if args.format == "onnx" else "model.pt"
    )
    if args.format == "onnx":
        export_onnx(
            checkpoint,
            out,
            opset=args.opset,
            image_size=args.image_size,
            num_slices=args.slices,
        )
        print(f"onnx: {out}")
        print(
            "tensorrt: "
            + tensorrt_command(out, image_size=image_size, num_slices=num_slices)
        )
        if args.verify:
            from knee_mri.export import verify_onnx

            try:
                diff = verify_onnx(out, checkpoint, args.image_size, args.slices)
            except ImportError:
                print("verify skipped: pip install onnxruntime", file=sys.stderr)
            else:
                print(
                    f"parity: max |logit diff| {diff['max_abs_diff']:.2e}, "
                    f"max |probability diff| {diff['max_prob_diff']:.2e}"
                )
    else:
        export_torchscript(
            checkpoint, out, image_size=args.image_size, num_slices=args.slices
        )
        print(f"torchscript: {out}")
    return 0


def cmd_train(args) -> int:
    from knee_mri.train import train

    config = Config.load(args.config)
    config = config.override(
        data__cache_dir=args.cache,
        data__num_workers=args.workers,
        train__out_dir=args.out,
        train__epochs=args.epochs,
        train__batch_size=args.batch_size,
        train__lr=args.lr,
        train__device=args.device,
        train__amp_dtype=args.amp_dtype,
        train__amp=False if args.no_amp else None,
        train__accum_steps=args.accum,
        train__compile=True if args.compile else None,
        train__ema_decay=args.ema_decay,
        train__tf32=False if args.no_tf32 else None,
        data__mmap=True if args.mmap else None,
        train__distributed=True if args.distributed else None,
        train__resume=True if args.resume else None,
        model__backbone=args.backbone,
        model__pretrained=True if args.pretrained else None,
    )
    if args.seed is not None:
        config.seed = args.seed
    result = train(config)
    if "best_val_macro_auc" in result:
        print(f"best val macro AUC: {result['best_val_macro_auc']:.4f}")
        print(f"checkpoint: {result['checkpoint']}")
    return 0


def cmd_cv(args) -> int:
    from knee_mri.cv import cross_validate

    config = Config.load(args.config)
    config = config.override(
        data__cache_dir=args.cache,
        data__num_workers=args.workers,
        train__device=args.device,
        train__epochs=args.epochs,
        train__batch_size=args.batch_size,
        train__lr=args.lr,
        model__backbone=args.backbone,
        model__pretrained=True if args.pretrained else None,
    )
    if args.seed is not None:
        config.seed = args.seed
    summary = cross_validate(
        config,
        folds=args.folds,
        out_dir=args.out,
        tta=args.tta,
        predict_test=not args.no_test,
    )
    print(f"out-of-fold macro AUC: {summary['oof_macro_auc']:.4f}")
    print(f"out-of-fold macro F1 : {summary['oof_macro_f1']:.4f}")
    if summary.get("submission"):
        print(f"submission           : {summary['submission']} ({summary['submission_rows']} rows)")
    return 0


def _load_thresholds(path: str | None) -> dict[str, float] | None:
    if not path:
        return None
    payload = json.loads(Path(path).read_text())
    return payload.get("thresholds")


def cmd_evaluate(args) -> int:
    from knee_mri.data import label_matrix
    from knee_mri.device import resolve_device
    from knee_mri.infer import load_model, predict_cache
    from knee_mri.metrics import evaluate, format_report

    device = resolve_device(args.device)
    model, _ = load_model(args.checkpoint, device=device)
    result = predict_cache(model, args.cache, split=args.split, device=device)
    report = evaluate(label_matrix(result["index"]), result["probabilities"])
    print(format_report(report))
    if args.out:
        write_json(args.out, report)
        print(f"\nmetrics -> {args.out}")
    return 0


def cmd_predict(args) -> int:
    import numpy as np

    from knee_mri.infer import load_model, predict_cache, predict_dirs, resolve_input
    from knee_mri.labels import LABELS
    from knee_mri.submission import validate_submission, write_submission

    if not args.input and not args.cache:
        raise ValueError("pass either --input (studies) or --cache (prepared split)")

    from knee_mri.device import resolve_device

    device = resolve_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device=device)
    thresholds = _load_thresholds(args.thresholds)
    started = time.time()

    if args.cache:
        result = predict_cache(
            model, args.cache, split=args.split, batch_size=args.batch_size, device=device
        )
        study_ids, probabilities = result["study_ids"], result["probabilities"]
        attention = result["attention"]
    else:
        study_dirs = resolve_input(args.input)
        data_config = (checkpoint.get("config") or {}).get("data", {})
        result = predict_dirs(
            model,
            study_dirs,
            image_size=int(data_config.get("image_size", 64)),
            num_slices=int(data_config.get("num_slices", 16)),
            device=device,
            batch_size=args.batch_size,
        )
        study_ids, probabilities = result["study_ids"], result["probabilities"]
        attention = result["attention"]

    path = write_submission(study_ids, probabilities, args.out, wide=args.wide, thresholds=thresholds)
    check = validate_submission(path, expected_studies=study_ids)
    LOGGER.info("wrote %s (%d rows) in %.1fs", path, check["rows"], time.time() - started)

    if not check["valid"]:
        print(f"submission problems: {check['problems']}", file=sys.stderr)
        return 1

    if args.explain:
        from knee_mri.explain import save_attention_strips
        from knee_mri.io import load_study
        from knee_mri.labels import SEQUENCE_KEYS

        explain_dir = Path(args.explain)
        for index, study_id in enumerate(study_ids[:4]):
            try:
                if args.cache:
                    from knee_mri.preprocess import cache_path, load_prepared

                    payload = load_prepared(cache_path(args.cache, study_id))
                    volume = payload["vol"].astype(float) / 255.0
                    present = payload["present"].astype(bool)
                    series_map = {key: volume[i] for i, key in enumerate(SEQUENCE_KEYS) if present[i]}
                else:
                    study = load_study(study_dirs[index])
                    series_map = study.series
                save_attention_strips(series_map, attention[index], explain_dir / study_id)
            except Exception as error:  # pragma: no cover - best effort visualisation
                LOGGER.warning("could not explain %s: %s", study_id, error)

    frame = probabilities if probabilities.ndim == 2 else np.zeros((0, len(LABELS)))
    print(f"submission: {path}")
    print(f"studies: {len(study_ids)} | findings per study: {LABELS}")
    print(f"mean probability: {frame.mean():.3f}")
    return 0


def cmd_demo(args) -> int:
    from knee_mri.preprocess import build_cache
    from knee_mri.synthetic import SynthConfig, generate_dataset, save_preview
    from knee_mri.train import train

    workdir = Path(args.workdir)
    data_dir = workdir / "data" / "synthetic"
    cache_dir = workdir / "data" / "cache"
    runs_dir = workdir / "runs"
    config_path = QUICK_CONFIG if args.quick else DEFAULT_CONFIG

    num_studies = args.studies if not args.quick else min(args.studies, 80)
    if not (data_dir / "labels.csv").exists():
        generate_dataset(
            data_dir, SynthConfig(num_studies=num_studies, seed=args.seed, preview=4)
        )
        save_preview(data_dir, workdir / "preview.png", num_studies=4)
    else:
        LOGGER.info("reusing synthetic dataset at %s", data_dir)

    config = Config.load(config_path)
    config = config.override(
        data__root=str(data_dir),
        data__cache_dir=str(cache_dir),
        train__out_dir=str(runs_dir),
        train__epochs=args.epochs,
    )
    if args.seed is not None:
        config.seed = args.seed

    build_cache(
        data_dir,
        cache_dir,
        image_size=config.data.image_size,
        num_slices=config.data.num_slices,
    )
    result = train(config)

    checkpoint = result["checkpoint"]
    # parse through the real predict parser so new flags cannot drift out of sync
    predict_args = build_parser().parse_args(
        [
            "predict",
            "--checkpoint",
            str(checkpoint),
            "--input",
            str(data_dir),
            "--out",
            str(workdir / "submission.csv"),
            "--cache",
            str(cache_dir),
            "--split",
            "test",
            "--thresholds",
            str(runs_dir / "metrics_val.json"),
            "--explain",
            str(workdir / "explanations"),
            "--batch-size",
            "8",
        ]
    )
    cmd_predict(predict_args)

    summary = {
        "workdir": str(workdir),
        "checkpoint": checkpoint,
        "best_val_macro_auc": result["best_val_macro_auc"],
        "test": result["metrics"].get("test", {}).get("macro_auc"),
        "val": result["metrics"].get("val", {}).get("macro_auc"),
        "submission": str(workdir / "submission.csv"),
        "config": config.to_dict(),
    }
    write_json(workdir / "summary.json", summary)
    print("\n=== demo complete ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))
    print(f"\nstart the UI with: knee-mri serve --checkpoint {checkpoint} --cache {cache_dir}")
    return 0


def cmd_serve(args) -> int:
    try:
        import uvicorn
    except ImportError:
        print("install the web extras first: pip install 'knee-mri[app]'", file=sys.stderr)
        return 1

    from knee_mri.app.server import create_app

    checkpoint = args.checkpoint
    if checkpoint is None:
        candidate = Path("runs/default/best.pt")
        if not candidate.exists():
            candidate = Path("artifacts/demo/runs/best.pt")
        if not candidate.exists():
            print("no checkpoint found; pass --checkpoint PATH", file=sys.stderr)
            return 1
        checkpoint = str(candidate)

    app = create_app(checkpoint_path=checkpoint, cache_dir=args.cache, data_root=args.data)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_info(args) -> int:
    from knee_mri.data import dataset_summary
    from knee_mri.preprocess import load_cache_index, read_cache_meta

    if args.cache:
        index = load_cache_index(args.cache)
        print(json.dumps(read_cache_meta(args.cache), indent=2))
        print(json.dumps(dataset_summary(index), indent=2))
        return 0
    from knee_mri.io import load_manifest

    labels, splits = load_manifest(args.data or "data/synthetic")
    print(f"studies: {len(labels)}")
    print(labels[list(labels.columns[1:])].sum().to_string())
    if splits is not None:
        print(splits["split"].value_counts().to_string())
    return 0


def cmd_convert(args) -> int:
    from knee_mri.io import convert_dicom_dataset

    manifest = convert_dicom_dataset(args.dicom_root, args.out, args.labels, args.max_studies)
    print(f"converted {len(manifest)} studies -> {args.out}")
    return 0


COMMANDS = {
    "synth": cmd_synth,
    "prepare": cmd_prepare,
    "train": cmd_train,
    "cv": cmd_cv,
    "evaluate": cmd_evaluate,
    "predict": cmd_predict,
    "demo": cmd_demo,
    "serve": cmd_serve,
    "info": cmd_info,
    "doctor": cmd_doctor,
    "bench": cmd_bench,
    "export": cmd_export,
    "convert": cmd_convert,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "quiet", False):
        import logging

        logging.getLogger("knee_mri").setLevel(logging.WARNING)
    try:
        return COMMANDS[args.command](args)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
