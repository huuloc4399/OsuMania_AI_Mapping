"""CLI script (Week 4): Train Model 2 (Autoregressive 4K Pattern Generator)."""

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

from osu_jack.models.pattern_dataset import (
    load_pattern_manifest_records,
    make_torch_pattern_dataset,
)
from osu_jack.models.pattern_gen import (
    POPCOUNT_LUT,
    PatternGeneratorNet,
    compute_pattern_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: PatternGeneratorNet,
    loader: DataLoader,
    device: torch.device,
    label_smoothing: float = 0.05,
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    correct_raw = 0
    correct_masked = 0
    total_steps = 0

    popcount_t = torch.from_numpy(POPCOUNT_LUT).to(device)

    for batch in loader:
        audio_win = batch["audio_win"].to(device, non_blocking=True)
        prev_state = batch["prev_state"].to(device, non_blocking=True)
        density = batch["density"].to(device, non_blocking=True)
        delta_t = batch["delta_t"].to(device, non_blocking=True)
        cond = batch["cond"].to(device, non_blocking=True)
        target = batch["target_state"].to(device, non_blocking=True)
        mask = batch["valid_mask"].to(device, non_blocking=True)

        logits = model(audio_win, prev_state, density, delta_t, cond)
        loss = compute_pattern_loss(logits, target, mask, label_smoothing=label_smoothing)
        total_loss += float(loss.item())
        total_batches += 1

        logits_valid = logits[mask].clone()
        logits_valid[:, 0] = -1e9
        target_valid = target[mask]
        dens_valid = density[mask]

        if target_valid.numel() == 0:
            continue

        raw_pred = logits_valid.argmax(dim=-1)
        correct_raw += int((raw_pred == target_valid).sum().item())

        # Density-constrained accuracy (matches Model 1 -> Model 2 decoding constraint)
        allowed = popcount_t.unsqueeze(0) == dens_valid.unsqueeze(1)
        masked_logits = logits_valid.masked_fill(~allowed, -1e9)
        masked_pred = masked_logits.argmax(dim=-1)
        correct_masked += int((masked_pred == target_valid).sum().item())

        total_steps += int(target_valid.numel())

    return total_loss / max(1, total_batches), {
        "total_events": float(total_steps),
        "raw_state_acc": round(correct_raw / max(1, total_steps), 4),
        "density_masked_acc": round(correct_masked / max(1, total_steps), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 2 (Pattern Generator).")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/filtered_jack/dataset_manifest.jsonl"))
    parser.add_argument("--maps-cache-dir", type=Path, default=Path("data/audio_cache/maps"))
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/model2"))
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=-1.0)
    parser.add_argument("--weight-decay", type=float, default=-1.0)
    parser.add_argument("--label-smoothing", type=float, default=-1.0)
    parser.add_argument("--patience", type=int, default=-1)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-preload", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    m2_cfg = dict(cfg["model2_pattern_gen"])
    tr_cfg = m2_cfg["training"]

    set_seed(int(tr_cfg.get("seed", 42)))

    seq_len = int(tr_cfg.get("seq_len", 256))
    stride = int(tr_cfg.get("stride", 128))
    audio_window = int(m2_cfg.get("audio_window", 3))
    batch_size = args.batch_size or int(tr_cfg.get("batch_size", 32))
    epochs = args.epochs or int(tr_cfg.get("epochs", 35))
    lr = args.lr if args.lr > 0 else float(tr_cfg.get("lr", 5e-4))
    dropout = args.dropout if args.dropout >= 0 else float(m2_cfg.get("dropout", 0.15))
    m2_cfg["dropout"] = dropout
    weight_decay = (
        args.weight_decay if args.weight_decay >= 0 else float(tr_cfg.get("weight_decay", 0.01))
    )
    label_smoothing = (
        args.label_smoothing
        if args.label_smoothing >= 0
        else float(tr_cfg.get("label_smoothing", 0.05))
    )
    patience = args.patience if args.patience >= 0 else int(tr_cfg.get("early_stopping_patience", 10))
    preload = not args.no_preload
    augment = not args.no_augment
    use_amp = bool(tr_cfg.get("amp", True))

    train_items = load_pattern_manifest_records(args.manifest, args.maps_cache_dir, split="train")
    val_items = load_pattern_manifest_records(args.manifest, args.maps_cache_dir, split="val")
    test_items = load_pattern_manifest_records(args.manifest, args.maps_cache_dir, split="test")
    print(f"Loaded maps -> train: {len(train_items)}, val: {len(val_items)}, test: {len(test_items)}")

    train_ds = make_torch_pattern_dataset(
        train_items, seq_len=seq_len, stride=stride, audio_window=audio_window, preload=preload, augment=augment
    )
    val_ds = make_torch_pattern_dataset(
        val_items, seq_len=seq_len, stride=seq_len, audio_window=audio_window, preload=preload, augment=False
    )
    test_ds = (
        make_torch_pattern_dataset(
            test_items, seq_len=seq_len, stride=seq_len, audio_window=audio_window, preload=preload, augment=False
        )
        if test_items
        else None
    )
    print(f"Event chunks -> train: {len(train_ds)}, val: {len(val_ds)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = use_amp and device.type == "cuda"
    num_workers = 0 if preload else 2

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = PatternGeneratorNet(
        vocab_size=int(m2_cfg.get("vocab_size", 16)),
        in_channels=int(m2_cfg.get("in_channels", 4)),
        n_mels=int(m2_cfg.get("n_mels", 80)),
        audio_window=audio_window,
        cond_dim=int(m2_cfg.get("cond_dim", 3)),
        d_model=int(m2_cfg.get("d_model", 256)),
        nhead=int(m2_cfg.get("nhead", 8)),
        num_layers=int(m2_cfg.get("num_layers", 4)),
        dim_feedforward=int(m2_cfg.get("dim_feedforward", 512)),
        dropout=dropout,
        max_seq_len=int(m2_cfg.get("max_seq_len", 512)),
    ).to(device)

    if args.resume_from is not None:
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"Resumed weights from: {args.resume_from}")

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
            audio_win = batch["audio_win"].to(device, non_blocking=True)
            prev_state = batch["prev_state"].to(device, non_blocking=True)
            density = batch["density"].to(device, non_blocking=True)
            delta_t = batch["delta_t"].to(device, non_blocking=True)
            cond = batch["cond"].to(device, non_blocking=True)
            target = batch["target_state"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(audio_win, prev_state, density, delta_t, cond)
                loss = compute_pattern_loss(logits, target, mask, label_smoothing=label_smoothing)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)
        val_loss, val_metrics = evaluate(model, val_loader, device, label_smoothing=label_smoothing)
        score = float(val_metrics["density_masked_acc"])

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

        payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "model_config": m2_cfg,
            "val_metrics": val_metrics,
        }
        torch.save(payload, args.save_dir / "last_pattern.pt")
        if score > best_score:
            best_score = score
            no_improve = 0
            torch.save(payload, args.save_dir / "best_pattern.pt")
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break

    if test_ds is not None and len(test_ds) > 0:
        best_ckpt = torch.load(args.save_dir / "best_pattern.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state"])
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loss, test_metrics = evaluate(model, test_loader, device, label_smoothing=label_smoothing)
        print("Test evaluation (best_pattern.pt):", json.dumps({"test_loss": round(test_loss, 4), **test_metrics}))


if __name__ == "__main__":
    main()
