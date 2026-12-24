"""CLI script (Week 3): Train Model 1 (Onset & Density Detector)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from osu_jack.models.dataset import load_manifest_records, make_torch_onset_dataset
from osu_jack.models.metrics import compute_onset_eval_report
from osu_jack.models.onset_density import (
    MaskedFocalLoss,
    OnsetDensityNet,
    compute_balanced_class_weights,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: OnsetDensityNet,
    loader: DataLoader,
    criterion: MaskedFocalLoss,
    device: torch.device,
) -> tuple[float, dict[str, object]]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for batch in loader:
        spec = batch["spec"].to(device, non_blocking=True)
        cond = batch["cond"].to(device, non_blocking=True)
        density = batch["density"].to(device, non_blocking=True)
        mask = batch["valid_mask"].to(device, non_blocking=True)

        logits = model(spec, cond)
        loss = criterion(logits, density, mask)
        total_loss += float(loss.item())
        total_batches += 1

        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(density.cpu().numpy())
        all_masks.append(mask.cpu().numpy())

    report = compute_onset_eval_report(
        preds=np.concatenate(all_preds, axis=0),
        targets=np.concatenate(all_targets, axis=0),
        valid_mask=np.concatenate(all_masks, axis=0),
    )
    avg_loss = total_loss / max(1, total_batches)
    return avg_loss, {
        "total_steps": report.total_steps,
        "onset_precision": round(report.onset_precision, 4),
        "onset_recall": round(report.onset_recall, 4),
        "onset_f1": round(report.onset_f1, 4),
        "density_accuracy": round(report.density_accuracy, 4),
        "density_macro_f1": round(report.density_macro_f1, 4),
        "per_class_f1": {k: round(v, 4) for k, v in report.per_class_f1.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 1 (Onset & Density Detector).")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/filtered_jack/dataset_manifest.jsonl"))
    parser.add_argument("--maps-cache-dir", type=Path, default=Path("data/audio_cache/maps"))
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/model1"))
    parser.add_argument("--epochs", type=int, default=0, help="Override epochs from config.")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=0.0, help="Override learning rate.")
    parser.add_argument("--focal-gamma", type=float, default=-1.0, help="Override focal loss gamma.")
    parser.add_argument("--seq-len", type=int, default=0, help="Override chunk sequence length.")
    parser.add_argument("--dropout", type=float, default=-1.0, help="Override model dropout.")
    parser.add_argument("--weight-decay", type=float, default=-1.0, help="Override AdamW weight decay.")
    parser.add_argument("--label-smoothing", type=float, default=-1.0, help="Override label smoothing.")
    parser.add_argument("--patience", type=int, default=-1, help="Early stopping patience (0 disables).")
    parser.add_argument("--max-class-weight", type=float, default=-1.0, help="Override class weight cap.")
    parser.add_argument("--resume-from", type=Path, default=None, help="Optional checkpoint .pt to fine-tune from.")
    parser.add_argument("--no-augment", action="store_true", help="Disable SpecAugment & random crop.")
    parser.add_argument("--no-preload", action="store_true", help="Read .npz lazily instead of RAM.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    m1_cfg = dict(cfg["model1_onset_density"])
    tr_cfg = m1_cfg["training"]

    seed = int(tr_cfg.get("seed", 42))
    set_seed(seed)

    seq_len = args.seq_len or int(tr_cfg.get("seq_len", 256))
    stride = max(1, seq_len // 2) if args.seq_len else int(tr_cfg.get("stride", 128))
    batch_size = args.batch_size or int(tr_cfg.get("batch_size", 32))
    epochs = args.epochs or int(tr_cfg.get("epochs", 30))
    lr = args.lr if args.lr > 0 else float(tr_cfg.get("lr", 1e-3))
    weight_decay = args.weight_decay if args.weight_decay >= 0 else float(tr_cfg.get("weight_decay", 1e-2))
    focal_gamma = args.focal_gamma if args.focal_gamma >= 0 else float(tr_cfg.get("focal_gamma", 1.5))
    label_smoothing = (
        args.label_smoothing if args.label_smoothing >= 0 else float(tr_cfg.get("label_smoothing", 0.05))
    )
    dropout = args.dropout if args.dropout >= 0 else float(m1_cfg.get("dropout", 0.35))
    m1_cfg["dropout"] = dropout
    patience = args.patience if args.patience >= 0 else int(tr_cfg.get("early_stopping_patience", 10))
    augment = (not args.no_augment) and bool(tr_cfg.get("augment", True))
    max_class_weight = (
        args.max_class_weight if args.max_class_weight > 0 else float(tr_cfg.get("max_class_weight", 4.0))
    )
    preload = not args.no_preload
    num_workers = 0 if preload else int(tr_cfg.get("num_workers", 2))
    use_amp = bool(tr_cfg.get("amp", True))

    train_items = load_manifest_records(args.manifest, args.maps_cache_dir, split="train")
    val_items = load_manifest_records(args.manifest, args.maps_cache_dir, split="val")
    test_items = load_manifest_records(args.manifest, args.maps_cache_dir, split="test")
    print(f"Loaded maps -> train: {len(train_items)}, val: {len(val_items)}, test: {len(test_items)}")
    if not train_items or not val_items:
        raise RuntimeError("Need non-empty train and val splits to train Model 1.")

    train_ds = make_torch_onset_dataset(
        train_items, seq_len=seq_len, stride=stride, preload=preload, augment=augment
    )
    val_ds = make_torch_onset_dataset(
        val_items, seq_len=seq_len, stride=seq_len, preload=preload, augment=False
    )
    test_ds = (
        make_torch_onset_dataset(test_items, seq_len=seq_len, stride=seq_len, preload=preload)
        if test_items
        else None
    )
    print(f"Chunks -> train: {len(train_ds)}, val: {len(val_ds)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = use_amp and device.type == "cuda"

    class_counts = train_ds.compute_class_counts()
    class_weights = compute_balanced_class_weights(class_counts, max_weight=max_class_weight)
    print("Train class counts:", class_counts.tolist())
    print("Class weights:", [round(float(w), 3) for w in class_weights])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = OnsetDensityNet(
        in_channels=int(m1_cfg.get("in_channels", 4)),
        n_mels=int(m1_cfg.get("n_mels", 80)),
        cond_dim=int(m1_cfg.get("cond_dim", 3)),
        hidden_dim=int(m1_cfg.get("hidden_dim", 256)),
        num_layers=int(m1_cfg.get("num_layers", 2)),
        dropout=dropout,
        num_classes=int(m1_cfg.get("num_classes", 5)),
    ).to(device)

    if args.resume_from is not None:
        resume_ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state"])
        print(f"Resumed weights from: {args.resume_from}")

    criterion = MaskedFocalLoss(
        gamma=focal_gamma,
        class_weights=class_weights.to(device),
        label_smoothing=label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.save_dir / "train_history.jsonl"
    if history_path.exists():
        history_path.unlink()
    best_score = -1.0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            spec = batch["spec"].to(device, non_blocking=True)
            cond = batch["cond"].to(device, non_blocking=True)
            density = batch["density"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(spec, cond)
                loss = criterion(logits, density, mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device)

        score = float(val_metrics["onset_f1"]) + 0.5 * float(val_metrics["density_macro_f1"])
        row = {
            "epoch": epoch,
            "lr": round(scheduler.get_last_lr()[0], 6),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            **val_metrics,
        }
        print(json.dumps(row, ensure_ascii=False))
        with history_path.open("a", encoding="utf-8") as hist_fh:
            hist_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        ckpt_payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "model_config": m1_cfg,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, args.save_dir / "last_onset.pt")
        if score > best_score:
            best_score = score
            no_improve = 0
            torch.save(ckpt_payload, args.save_dir / "best_onset.pt")
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break

    if test_ds is not None and len(test_ds) > 0:
        best_ckpt = torch.load(args.save_dir / "best_onset.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state"])
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loss, test_metrics = evaluate(model, test_loader, criterion, device)
        print("Test evaluation (best_onset.pt):", json.dumps({"test_loss": round(test_loss, 4), **test_metrics}))


if __name__ == "__main__":
    main()
