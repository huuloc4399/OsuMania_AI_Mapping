"""Week 3 milestone check: Export a 1-column .osz preview from Model 1 onset predictions."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from osu_jack.audio.beat_tracker import estimate_bpm_and_offset
from osu_jack.audio.features import SpectrogramConfig, compute_4ch_log_mel
from osu_jack.audio.grid import align_mel_to_grid, build_beat_grid
from osu_jack.audio.separator import DemucsSeparator
from osu_jack.models.onset_density import OnsetDensityNet
from osu_jack.osu_io import build_mania_4k_beatmap, package_osz, write_osu_file
from osu_jack.osu_io.models import BeatmapData, TimingPoint


def _load_model(ckpt_path: Path, device: torch.device) -> tuple[OnsetDensityNet, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_cfg = ckpt["model_config"]
    model = OnsetDensityNet(
        in_channels=int(m_cfg.get("in_channels", 4)),
        n_mels=int(m_cfg.get("n_mels", 80)),
        cond_dim=int(m_cfg.get("cond_dim", 3)),
        hidden_dim=int(m_cfg.get("hidden_dim", 256)),
        num_layers=int(m_cfg.get("num_layers", 2)),
        dropout=float(m_cfg.get("dropout", 0.2)),
        num_classes=int(m_cfg.get("num_classes", 5)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, m_cfg


def _pick_onsets(
    logits: np.ndarray,
    onset_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts (T, 5) logits to boolean onset mask and predicted density (1..4)."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    if onset_threshold is None:
        pred_cls = np.argmax(probs, axis=-1)
        return pred_cls > 0, pred_cls

    p_onset = 1.0 - probs[:, 0]
    on_mask = p_onset >= onset_threshold
    density = np.zeros(len(logits), dtype=np.int64)
    density[on_mask] = np.argmax(probs[on_mask, 1:], axis=-1) + 1
    return on_mask, density


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 1-column Model 1 onset preview to .osz.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/model1/best_onset.pt"))
    parser.add_argument("--audio-config", type=Path, default=Path("configs/audio.yaml"))
    parser.add_argument("--out-osz", type=Path, default=Path("outputs/preview_model1.osz"))
    parser.add_argument("--star-rating", type=float, default=5.5)
    parser.add_argument(
        "--onset-threshold",
        type=float,
        default=None,
        help="Optional threshold on 1 - P(none), e.g. 0.45. Default uses argmax.",
    )
    parser.add_argument("--column", type=int, default=0, help="Column index (0..3) for 1-col test.")

    # Mode A: Test on an entry from dataset_manifest.jsonl + cached .npz
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--maps-cache-dir", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--index", type=int, default=0)

    # Mode B: Inference on a fresh audio file
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--offset-ms", type=float, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = _load_model(args.checkpoint, device)

    if args.audio is not None:
        audio_cfg = yaml.safe_load(args.audio_config.read_text(encoding="utf-8"))
        spec_cfg = SpectrogramConfig.from_dict(audio_cfg)
        subdivision = int(audio_cfg.get("grid", {}).get("subdivision", 8))

        bpm, offset_ms = estimate_bpm_and_offset(args.audio, args.bpm, args.offset_ms)
        separator = DemucsSeparator(device=str(device))
        stems, stems_sr = separator.separate_file(args.audio)
        mel_4ch, duration_ms = compute_4ch_log_mel(stems, stems_sr, spec_cfg)

        dummy_bm = BeatmapData(
            timing_points=[TimingPoint(time=offset_ms, beat_length=60000.0 / bpm, uninherited=True)]
        )
        grid_times_ms, step_dt_ms = build_beat_grid(dummy_bm, duration_ms=duration_ms, subdivision=subdivision)
        spec_grid = align_mel_to_grid(
            mel_4ch, grid_times_ms, sample_rate=spec_cfg.sample_rate, hop_length=spec_cfg.hop_length
        )
        audio_path = args.audio
        title = args.audio.stem
        artist = "AI Test"
    elif args.manifest and args.maps_cache_dir and args.dataset_dir:
        recs = [
            json.loads(line)
            for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        subset = [r for r in recs if r.get("split") == args.split and (args.maps_cache_dir / f"{r['osu_hash']}.npz").exists()]
        if not subset:
            raise RuntimeError(f"No cached maps found for split={args.split}")
        rec = subset[args.index % len(subset)]
        with np.load(args.maps_cache_dir / f"{rec['osu_hash']}.npz") as data:
            spec_grid = data["spec_grid"].astype(np.float32)
            grid_times_ms = data["grid_times_ms"].astype(np.float32)
            step_dt_ms = data["step_dt_ms"].astype(np.float32)
            bpm = float(data["bpm"])
        offset_ms = float(grid_times_ms[0]) if len(grid_times_ms) else 0.0
        audio_path = args.dataset_dir / rec["audio_relpath"]
        title = f"{rec.get('title', 'Test')} [M1 Preview]"
        artist = rec.get("artist", "Unknown")
    else:
        raise ValueError("Provide either --audio OR (--manifest, --maps-cache-dir, --dataset-dir).")

    n_steps = spec_grid.shape[-1]
    cond = np.zeros((n_steps, 3), dtype=np.float32)
    cond[:, 0] = args.star_rating / 10.0
    cond[:, 1] = bpm / 200.0
    cond[:, 2] = step_dt_ms / 150.0

    with torch.no_grad():
        spec_t = torch.from_numpy(spec_grid).unsqueeze(0).to(device)
        cond_t = torch.from_numpy(cond).unsqueeze(0).to(device)
        logits = model(spec_t, cond_t)[0].cpu().numpy()

    on_mask, _ = _pick_onsets(logits, args.onset_threshold)
    notes = [(round(float(grid_times_ms[i])), args.column) for i in np.flatnonzero(on_mask)]

    bm = build_mania_4k_beatmap(
        notes=notes,
        audio_filename=audio_path.name,
        bpm=bpm,
        offset_ms=offset_ms,
        title=title,
        artist=artist,
        version=f"Model1-1Col-SR{args.star_rating:.1f}",
    )

    with tempfile.TemporaryDirectory() as tmp:
        osu_path = Path(tmp) / "model1_1col_preview.osu"
        write_osu_file(bm, osu_path)
        package_osz([osu_path], audio_path, args.out_osz)

    print(f"Exported {len(notes)} onset notes (BPM={bpm:.2f}) -> {args.out_osz}")


if __name__ == "__main__":
    main()
