"""Training loop: CPU-friendly, reproducible, checkpointing on validation AUC."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from knee_mri.config import Config
from knee_mri.data import (
    KneeStudyDataset,
    make_loader,
    positive_weights,
    split_index,
)
from knee_mri.labels import LABELS, NUM_LABELS
from knee_mri.losses import build_loss, study_loss
from knee_mri.metrics import evaluate, format_report
from knee_mri.models import build_model, count_parameters
from knee_mri.preprocess import load_cache_index
from knee_mri.utils import ensure_dir, get_logger, set_seed, write_json

LOGGER = get_logger(__name__)
CHECKPOINT_NAME = "best.pt"


def _lr_lambda(warmup_epochs: int, total_epochs: int):
    def schedule(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return schedule


def _move(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


@torch.no_grad()
def predict_loader(model: nn.Module, loader, device: torch.device, criterion=None, amp: bool = False):
    """Collect probabilities, labels and attention weights for a whole loader."""
    model.eval()
    probabilities, labels, attention, study_ids = [], [], [], []
    total_loss, batches = 0.0, 0
    use_amp = amp and device.type == "cuda"
    for batch in loader:
        batch = _move(batch, device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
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
    """
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ensure_dir(config.train.out_dir)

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

    LOGGER.info(
        "train=%d val=%d | labels=%d | device=%s",
        len(train_index),
        len(val_index),
        NUM_LABELS,
        device,
    )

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
    )
    val_dataset = KneeStudyDataset(config.data.cache_dir, val_index, train=False)
    train_loader = make_loader(
        train_dataset, config.train.batch_size, shuffle=True, num_workers=config.data.num_workers
    )
    val_loader = make_loader(
        val_dataset, config.train.batch_size, shuffle=False, num_workers=config.data.num_workers
    )

    model = build_model(
        width=config.model.width,
        dropout=config.model.dropout,
        sequence_embedding=config.model.sequence_embedding,
        backbone=config.model.backbone,
        pretrained=config.model.pretrained,
    ).to(device)
    LOGGER.info(
        "model parameters: %s | backbone: %s | device: %s",
        f"{count_parameters(model):,}",
        config.model.backbone,
        device,
    )
    if config.model.freeze_epochs > 0:
        model.set_encoder_trainable(False)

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
    use_amp = config.train.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    accum_steps = max(1, int(config.train.accum_steps))

    history: list[dict[str, float]] = []
    best_auc, best_epoch, stale = -1.0, -1, 0
    checkpoint_path = Path(out_dir) / CHECKPOINT_NAME

    for epoch in range(1, config.train.epochs + 1):
        started = time.time()
        model.train()
        if config.model.freeze_epochs > 0:
            model.set_encoder_trainable(epoch > config.model.freeze_epochs)
        optimizer.zero_grad(set_to_none=True)
        running, batches = 0.0, 0
        for step, batch in enumerate(train_loader):
            batch = _move(batch, device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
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
            running += float(loss.detach())
            batches += 1
        scheduler.step()

        train_loss = running / max(1, batches)
        val = predict_loader(model, val_loader, device, criterion=criterion, amp=use_amp)
        report = evaluate(val["labels"], val["probabilities"])
        val_auc = report["macro_auc"]
        if not np.isfinite(val_auc):
            val_auc = 0.0

        entry = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_macro_auc": float(val_auc),
            "val_macro_f1": float(report["macro_f1"]),
            "seconds": round(time.time() - started, 2),
        }
        history.append(entry)
        LOGGER.info(
            "epoch %02d | train %.4f | val %.4f | val AUC %.4f | %.1fs",
            epoch,
            entry["train_loss"],
            entry["val_loss"],
            entry["val_macro_auc"],
            entry["seconds"],
        )

        improved = val_auc > best_auc + 1e-4
        if improved:
            best_auc, best_epoch, stale = val_auc, epoch, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_kwargs": {
                        "width": config.model.width,
                        "dropout": config.model.dropout,
                        "sequence_embedding": config.model.sequence_embedding,
                        "backbone": config.model.backbone,
                    },
                    "config": config.to_dict(),
                    "labels": list(LABELS),
                    "epoch": epoch,
                    "val_macro_auc": float(val_auc),
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= config.train.early_stop_patience:
                LOGGER.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
                break

    # ------------------------------------------------------------------ final report
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    artifacts: dict[str, object] = {}
    for split in report_splits:
        try:
            subset = split_index(index, split)
        except ValueError:
            continue
        dataset = KneeStudyDataset(config.data.cache_dir, subset, train=False)
        loader = make_loader(dataset, config.train.batch_size, shuffle=False)
        result = predict_loader(model, loader, device, criterion=criterion, amp=use_amp)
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
            "parameters": count_parameters(model),
            "device": str(device),
            "backbone": config.model.backbone,
            "amp": bool(use_amp),
        },
    )
    _save_curves(history, Path(out_dir) / "curves.png")
    LOGGER.info("checkpoint: %s", checkpoint_path)
    return {
        "checkpoint": str(checkpoint_path),
        "history": history,
        "metrics": artifacts,
        "best_val_macro_auc": best_auc,
        "out_dir": str(out_dir),
    }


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
