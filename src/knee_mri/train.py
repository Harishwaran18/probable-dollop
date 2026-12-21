"""Training loop: CPU-friendly, reproducible, checkpointing on validation AUC."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DistributedSampler

from knee_mri.config import Config
from knee_mri.data import (
    KneeStudyDataset,
    make_loader,
    positive_weights,
    split_index,
)
from knee_mri.device import AmpPolicy, amp_policy, channels_last_ok, resolve_device
from knee_mri.distributed import barrier, broadcast_bool, cleanup, init_distributed
from knee_mri.ema import ModelEMA
from knee_mri.labels import LABELS, NUM_LABELS
from knee_mri.losses import build_loss, study_loss
from knee_mri.metrics import evaluate, format_report
from knee_mri.models import build_model, count_parameters
from knee_mri.nvidia import configure_cuda
from knee_mri.preprocess import load_cache_index
from knee_mri.utils import ensure_dir, get_logger, set_seed, write_json

LOGGER = get_logger(__name__)
CHECKPOINT_NAME = "best.pt"
LAST_CHECKPOINT_NAME = "last.pt"


def _lr_lambda(warmup_epochs: int, total_epochs: int):
    def schedule(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return schedule


def _move(batch: dict, device: torch.device) -> dict:
    """Host to device; ``non_blocking`` overlaps the copy with pinned memory."""
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _unwrap(model: nn.Module) -> nn.Module:
    """Peel DDP and ``torch.compile`` wrappers to reach the real module."""
    while True:
        if isinstance(model, nn.parallel.DistributedDataParallel):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            return model


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    criterion=None,
    policy: AmpPolicy | None = None,
):
    """Collect probabilities, labels and attention weights for a whole loader."""
    policy = policy or AmpPolicy(False, None)
    model.eval()
    probabilities, labels, attention, study_ids = [], [], [], []
    total_loss, batches = 0.0, 0
    for batch in loader:
        batch = _move(batch, device)
        with policy.autocast(device):
            outputs = model(batch["image"], batch["seq_mask"])
        probabilities.append(torch.sigmoid(outputs["logits"].float()).cpu().numpy())
        labels.append(batch["labels"].cpu().numpy())
        attention.append(outputs["attention"].cpu().numpy())
        study_ids.extend(list(batch["study_id"]))
        if criterion is not None:
            loss, _ = study_loss(outputs, batch, criterion, aux_weight=0.0)
            total_loss += float(loss)
            batches += 1
    return {
        "probabilities": np.concatenate(probabilities) if probabilities else np.zeros((0, NUM_LABELS)),
        "labels": np.concatenate(labels) if labels else np.zeros((0, NUM_LABELS)),
        "attention": np.concatenate(attention) if attention else np.zeros((0, 0, 0)),
        "study_ids": study_ids,
        "loss": total_loss / max(1, batches),
    }


def train(
    config: Config,
    train_index=None,
    val_index=None,
    index=None,
    report_splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, object]:
    """Train a model and return the final metrics plus artefact paths.

    ``train_index`` / ``val_index`` let a caller (cross-validation) supply its
    own folds; when omitted the ``train`` and ``val`` splits of the cache are
    used.

    With ``--distributed`` under ``torchrun`` every rank trains, rank 0 owns the
    validation pass, the checkpoint and the reports, and the early-stopping
    decision is broadcast so the group exits together.
    """
    set_seed(config.seed)
    device = resolve_device(config.train.device)
    context = init_distributed(config.train.distributed, device)
    if context.device is not None:
        device = context.device
    main = context.is_main
    policy = amp_policy(device, config.train.amp, config.train.amp_dtype)
    cuda_flags = configure_cuda(
        device,
        tf32=config.train.tf32,
        cudnn_benchmark=config.train.cudnn_benchmark,
        deterministic=config.train.deterministic,
    )
    out_dir = ensure_dir(config.train.out_dir)

    def log(message: str, *args) -> None:
        if main:
            LOGGER.info(message, *args)

    try:
        if index is None:
            index = load_cache_index(config.data.cache_dir)
        if train_index is None or val_index is None:
            train_index = split_index(index, "train")
            try:
                val_index = split_index(index, "val")
            except ValueError:
                LOGGER.warning("no 'val' split found - holding out 20%% of train")
                shuffled = train_index.sample(frac=1.0, random_state=config.seed)
                cut = max(1, int(0.8 * len(shuffled)))
                train_index, val_index = shuffled.iloc[:cut], shuffled.iloc[cut:]

        log(
            "train=%d val=%d | labels=%d | device=%s | precision=%s | workers=%d",
            len(train_index),
            len(val_index),
            NUM_LABELS,
            device,
            str(policy.dtype).replace("torch.", "") if policy.enabled else "fp32",
            config.data.num_workers,
        )
        if context.enabled:
            log("distributed: %d ranks", context.world_size)

        train_dataset = KneeStudyDataset(
            config.data.cache_dir,
            train_index,
            train=config.data.augment,
            intensity_jitter=config.data.intensity_jitter,
            noise_sigma=config.data.noise_sigma,
            hflip=config.data.hflip,
            rotation=config.data.rotation,
            scale=config.data.scale,
            translate=config.data.translate,
            slice_dropout=config.data.slice_dropout,
            seq_dropout=config.data.seq_dropout,
            seed=config.seed,
            mmap=config.data.mmap,
        )
        val_dataset = KneeStudyDataset(config.data.cache_dir, val_index, train=False)
        data_shape = tuple(val_dataset[0]["image"].shape)

        train_sampler = None
        if context.enabled:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=context.world_size,
                rank=context.rank,
                shuffle=True,
                drop_last=True,
            )
        train_loader = make_loader(
            train_dataset,
            config.train.batch_size,
            shuffle=True,
            num_workers=config.data.num_workers,
            device=device,
            prefetch_factor=config.data.prefetch_factor,
            sampler=train_sampler,
            drop_last=context.enabled,
        )
        val_loader = make_loader(
            val_dataset,
            config.train.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            device=device,
            prefetch_factor=config.data.prefetch_factor,
        )

        model = build_model(
            width=config.model.width,
            dropout=config.model.dropout,
            sequence_embedding=config.model.sequence_embedding,
            backbone=config.model.backbone,
            pretrained=config.model.pretrained,
        ).to(device)
        if config.train.channels_last and channels_last_ok(device):
            model.to_channels_last(True)
        if config.train.compile and hasattr(torch, "compile"):
            try:
                model = torch.compile(model)
                log("torch.compile enabled (the first step will be slow)")
            except (RuntimeError, ImportError, AttributeError) as exc:
                log("torch.compile unavailable, continuing eagerly: %s", exc)
        log(
            "model parameters: %s | backbone: %s | device: %s",
            f"{count_parameters(model):,}",
            config.model.backbone,
            device,
        )
        if context.enabled:
            model = nn.parallel.DistributedDataParallel(
                model,
                device_ids=[device.index] if device.type == "cuda" else None,
            )
        base_model = _unwrap(model)
        if config.model.freeze_epochs > 0:
            base_model.set_encoder_trainable(False)

        pos_weight = None
        if config.train.pos_weight:
            pos_weight = torch.from_numpy(positive_weights(train_index)).to(device)
        criterion = build_loss(
            config.train.loss,
            pos_weight=pos_weight,
            gamma_neg=config.train.asl_gamma_neg,
            gamma_pos=config.train.asl_gamma_pos,
            clip=config.train.asl_clip,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, _lr_lambda(config.train.warmup_epochs, config.train.epochs)
        )
        scaler = torch.amp.GradScaler("cuda", enabled=policy.needs_scaler)
        accum_steps = max(1, int(config.train.accum_steps))
        ema = ModelEMA(base_model, decay=config.train.ema_decay) if config.train.ema_decay > 0 else None
        if ema is not None:
            log("EMA enabled (decay %.4f)", config.train.ema_decay)

        history: list[dict[str, float]] = []
        best_auc, best_epoch, stale = -1.0, -1, 0
        start_epoch = 1
        checkpoint_path = Path(out_dir) / CHECKPOINT_NAME
        last_path = Path(out_dir) / LAST_CHECKPOINT_NAME
        history_path = Path(out_dir) / "history.json"

        if config.train.resume:
            if last_path.exists():
                source = last_path
            elif checkpoint_path.exists():
                source = checkpoint_path
            else:
                source = None
            if source is None:
                log("resume requested but no checkpoint in %s - starting fresh", out_dir)
            else:
                saved = torch.load(source, map_location=device, weights_only=False)
                base_model.load_state_dict(saved["model_state"])
                if "optimizer" in saved:
                    optimizer.load_state_dict(saved["optimizer"])
                if "scheduler" in saved:
                    scheduler.load_state_dict(saved["scheduler"])
                start_epoch = int(saved.get("epoch", 0)) + 1
                best_auc = float(saved.get("best_val_macro_auc", -1.0))
                best_epoch = int(saved.get("best_epoch", -1))
                if ema is not None and saved.get("ema_state"):
                    ema.load_state_dict(saved["ema_state"])
                if history_path.exists():
                    history = json.loads(history_path.read_text())
                log("resumed %s at epoch %d (best AUC %.4f)", source.name, start_epoch, best_auc)

        for epoch in range(start_epoch, config.train.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            started = time.time()
            model.train()
            if config.model.freeze_epochs > 0:
                base_model.set_encoder_trainable(epoch > config.model.freeze_epochs)
            optimizer.zero_grad(set_to_none=True)
            running, batches = 0.0, 0
            for step, batch in enumerate(train_loader):
                batch = _move(batch, device)
                with policy.autocast(device):
                    outputs = model(batch["image"], batch["seq_mask"])
                    loss, _ = study_loss(
                        outputs, batch, criterion, aux_weight=config.train.aux_slice_weight
                    )
                scaler.scale(loss / accum_steps).backward()
                if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                    if config.train.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.update(base_model)
                running += float(loss.detach())
                batches += 1
            scheduler.step()

            seconds = time.time() - started
            train_loss = running / max(1, batches)
            throughput = len(train_index) / max(seconds, 1e-6)

            stop = False
            if main:
                # Validation must bypass DDP: its forward pass broadcasts buffers,
                # which would deadlock against the other ranks waiting at the barrier.
                val = predict_loader(
                    base_model, val_loader, device, criterion=criterion, policy=policy
                )
                report = evaluate(val["labels"], val["probabilities"])
                raw_auc = report["macro_auc"] if np.isfinite(report["macro_auc"]) else 0.0
                val_auc, weights, ema_auc = raw_auc, "raw", None
                if ema is not None:
                    ema_val = predict_loader(
                        ema.module, val_loader, device, criterion=criterion, policy=policy
                    )
                    ema_report = evaluate(ema_val["labels"], ema_val["probabilities"])
                    ema_auc = ema_report["macro_auc"] if np.isfinite(ema_report["macro_auc"]) else 0.0
                    if ema_auc > raw_auc:
                        val, report, val_auc, weights = ema_val, ema_report, ema_auc, "ema"

                entry = {
                    "epoch": epoch,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "train_loss": train_loss,
                    "val_loss": val["loss"],
                    "val_macro_auc": float(val_auc),
                    "val_macro_f1": float(report["macro_f1"]),
                    "val_macro_auc_raw": float(raw_auc),
                    "val_macro_auc_ema": None if ema_auc is None else float(ema_auc),
                    "weights": weights,
                    "seconds": round(seconds, 2),
                    "studies_per_second": round(throughput, 2),
                }
                history.append(entry)
                LOGGER.info(
                    "epoch %02d | train %.4f | val %.4f | val AUC %.4f (%s) | %.1fs | %.1f studies/s",
                    epoch,
                    entry["train_loss"],
                    entry["val_loss"],
                    entry["val_macro_auc"],
                    weights,
                    entry["seconds"],
                    throughput,
                )
                if ema is not None:
                    LOGGER.info(
                        "epoch %02d | val AUC raw %.4f | ema %.4f", epoch, raw_auc, ema_auc
                    )

                improved = val_auc > best_auc + 1e-4
                if improved:
                    best_auc, best_epoch, stale = val_auc, epoch, 0
                else:
                    stale += 1

                if improved:
                    winner = ema.module if weights == "ema" else base_model
                    torch.save(
                        {
                            "model_state": {k: v.detach().clone() for k, v in winner.state_dict().items()},
                            "ema_state": ema.state_dict() if ema is not None else None,
                            "weights": weights,
                            "model_kwargs": {
                                "width": config.model.width,
                                "dropout": config.model.dropout,
                                "sequence_embedding": config.model.sequence_embedding,
                                "backbone": config.model.backbone,
                            },
                            "config": config.to_dict(),
                            "data_shape": list(data_shape),
                            "labels": list(LABELS),
                            "epoch": epoch,
                            "val_macro_auc": float(val_auc),
                            "best_val_macro_auc": float(best_auc),
                            "best_epoch": best_epoch,
                        },
                        checkpoint_path,
                    )
                if config.train.save_every > 0 and epoch % config.train.save_every == 0:
                    torch.save(
                        {
                            "model_state": base_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "epoch": epoch,
                            "best_val_macro_auc": float(best_auc),
                            "best_epoch": best_epoch,
                        },
                        last_path,
                    )
                    write_json(history_path, history)
                stop = stale >= config.train.early_stop_patience

            if broadcast_bool(stop, context):
                log("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
                break

        # ------------------------------------------------------------------ final report
        barrier(context)
        results: dict[str, object] = {"checkpoint": str(checkpoint_path)}
        if main:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            base_model.load_state_dict(checkpoint["model_state"])

            artifacts: dict[str, object] = {}
            for split in report_splits:
                try:
                    subset = split_index(index, split)
                except ValueError:
                    continue
                dataset = KneeStudyDataset(config.data.cache_dir, subset, train=False)
                loader = make_loader(
                    dataset,
                    config.train.batch_size,
                    shuffle=False,
                    num_workers=config.data.num_workers,
                    device=device,
                    prefetch_factor=config.data.prefetch_factor,
                )
                result = predict_loader(base_model, loader, device, criterion=criterion, policy=policy)
                report = evaluate(result["labels"], result["probabilities"])
                report["split"] = split
                artifacts[split] = report
                write_json(Path(out_dir) / f"metrics_{split}.json", report)
                if split != "train":
                    LOGGER.info("\n%s\n%s", split.upper(), format_report(report))

            config.save(Path(out_dir) / "config.yaml")
            write_json(Path(out_dir) / "history.json", history)
            write_json(
                Path(out_dir) / "run.json",
                {
                    "best_epoch": best_epoch,
                    "best_val_macro_auc": best_auc,
                    "epochs_run": len(history),
                    "checkpoint": str(checkpoint_path),
                    "parameters": count_parameters(base_model),
                    "device": str(device),
                    "backbone": config.model.backbone,
                    "amp": str(policy.dtype).replace("torch.", "") if policy.enabled else "fp32",
                    "channels_last": bool(base_model.channels_last),
                    "ema_decay": float(config.train.ema_decay),
                    "cuda": cuda_flags,
                    "distributed": context.enabled,
                    "world_size": context.world_size,
                    "studies_per_second": history[-1]["studies_per_second"] if history else 0.0,
                },
            )
            _save_curves(history, Path(out_dir) / "curves.png")
            LOGGER.info("checkpoint: %s", checkpoint_path)
            results = {
                "checkpoint": str(checkpoint_path),
                "history": history,
                "metrics": artifacts,
                "best_val_macro_auc": best_auc,
                "out_dir": str(out_dir),
            }
        barrier(context)
        return results
    finally:
        cleanup(context)


def _save_curves(history: list[dict[str, float]], path: Path) -> None:
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [entry["epoch"] for entry in history]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot(epochs, [entry["train_loss"] for entry in history], label="train")
    axes[0].plot(epochs, [entry["val_loss"] for entry in history], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[1].plot(epochs, [entry["val_macro_auc"] for entry in history], color="tab:green")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val macro ROC-AUC")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
