"""CLI script (Week 4): Generate a playable 4K Jack .osz beatmap from audio or test split."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from osu_jack.audio.beat_tracker import estimate_bpm_and_offset
from osu_jack.audio.features import SpectrogramConfig, compute_4ch_log_mel
from osu_jack.audio.grid import align_mel_to_grid, build_beat_grid
from osu_jack.audio.separator import DemucsSeparator
from osu_jack.osu_io import package_osz, write_osu_file
from osu_jack.osu_io.lazer import sanitize_filename
from osu_jack.osu_io.models import BeatmapData, TimingPoint
from osu_jack.pipeline import generate_jack_beatmap, load_model1, load_model2
from osu_jack.postprocess import PlayabilityConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate full 4K Jack .osz beatmap.")
    parser.add_argument("--model1", type=Path, default=Path("checkpoints/model1/best_onset.pt"))
    parser.add_argument("--model2", type=Path, default=Path("checkpoints/model2/best_pattern.pt"))
    parser.add_argument("--audio-config", type=Path, default=Path("configs/audio.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--out-osz", type=Path, default=Path("outputs/generated_jack_4k.osz"))

    parser.add_argument("--star-rating", type=float, default=6.5)
    parser.add_argument("--jack-ratio", type=float, default=0.55, help="Target jack density style (0.3-0.9).")
    parser.add_argument("--onset-threshold", type=float, default=0.42)
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--phrase-similarity", type=float, default=0.90)

    # Mode A: Fresh audio file
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--offset-ms", type=float, default=None)
    parser.add_argument("--no-timing-anlyz", action="store_true")

    # Mode B: Fast generation from cached test split
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--maps-cache-dir", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    post_cfg = m_cfg.get("postprocess", {})
    play_cfg = PlayabilityConfig.from_dict(m_cfg)
    snap_divs = tuple(int(d) for d in post_cfg.get("snap_divisors", [4, 8, 12]))

    model1 = load_model1(args.model1, device)
    model2, audio_window = load_model2(args.model2, device)

    if args.audio is not None:
        audio_cfg = yaml.safe_load(args.audio_config.read_text(encoding="utf-8"))
        spec_cfg = SpectrogramConfig.from_dict(audio_cfg)
        subdivision = int(audio_cfg.get("grid", {}).get("subdivision", 8))

        bpm, offset_ms = estimate_bpm_and_offset(
            args.audio,
            manual_bpm=args.bpm,
            manual_offset_ms=args.offset_ms,
            use_timing_anlyz=not args.no_timing_anlyz,
        )
        separator = DemucsSeparator(device=str(device))
        stems, stems_sr = separator.separate_file(args.audio)
        mel_4ch, duration_ms = compute_4ch_log_mel(stems, stems_sr, spec_cfg)

        dummy_bm = BeatmapData(
            timing_points=[TimingPoint(time=offset_ms, beat_length=60000.0 / bpm, uninherited=True)]
        )
        grid_times_ms, step_dt_ms = build_beat_grid(
            dummy_bm, duration_ms=duration_ms, subdivision=subdivision
        )
        spec_grid = align_mel_to_grid(
            mel_4ch, grid_times_ms, sample_rate=spec_cfg.sample_rate, hop_length=spec_cfg.hop_length
        )
        audio_path = args.audio
        title = args.audio.stem
        artist = "AI Generated"
    elif args.manifest and args.maps_cache_dir and args.dataset_dir:
        recs = [
            json.loads(line)
            for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        subset = [
            r
            for r in recs
            if r.get("split") == args.split
            and (args.maps_cache_dir / f"{r['osu_hash']}.npz").exists()
        ]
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
        title = rec.get("title", "AI Jack Test")
        artist = rec.get("artist", "Unknown")
    else:
        raise ValueError("Provide either --audio OR (--manifest, --maps-cache-dir, --dataset-dir).")

    stem_bal = tuple(float(x) for x in post_cfg.get("stem_balance", [1.0, 0.80, 1.20, 1.15]))
    res = generate_jack_beatmap(
        spec_grid=spec_grid,
        grid_times_ms=grid_times_ms,
        step_dt_ms=step_dt_ms,
        bpm=bpm,
        offset_ms=offset_ms,
        audio_filename=audio_path.name,
        model1=model1,
        model2=model2,
        audio_window=audio_window,
        star_rating=args.star_rating,
        jack_ratio_target=args.jack_ratio,
        onset_threshold=args.onset_threshold,
        temperature=args.temperature,
        top_k=args.top_k,
        snap_divisors=snap_divs,
        playability_cfg=play_cfg,
        stem_balance=stem_bal,
        kiai_sr_boost=float(post_cfg.get("kiai_sr_boost", 0.8)),
        kiai_density_boost=float(post_cfg.get("kiai_density_boost", 0.70)),
        kiai_smooth_steps=int(post_cfg.get("kiai_smooth_steps", 64)),
        kiai_min_steps=int(post_cfg.get("kiai_min_steps", 64)),
        kiai_min_gap_steps=int(post_cfg.get("kiai_min_gap_steps", 48)),
        kiai_chordjack_bias=float(post_cfg.get("kiai_chordjack_bias", 0.75)),
        phrase_steps=int(post_cfg.get("phrase_steps", 32)),
        phrase_similarity=args.phrase_similarity,
        phrase_preserve_prob=float(post_cfg.get("phrase_preserve_prob", 0.85)),
        phrase_tail_keep_steps=int(post_cfg.get("phrase_tail_keep_steps", 8)),
        title=title,
        artist=artist,
        version=f"AI-Jack-SR{args.star_rating:.1f}",
    )

    with tempfile.TemporaryDirectory() as tmp:
        osu_name = sanitize_filename(f"{title}_AI_Jack") + ".osu"
        osu_path = Path(tmp) / osu_name
        write_osu_file(res.beatmap, osu_path)
        package_osz([osu_path], audio_path, args.out_osz)

    summary = {
        "out_osz": str(args.out_osz),
        "bpm": round(bpm, 3),
        "offset_ms": round(offset_ms, 2),
        "raw_onset_rows": res.raw_onset_count,
        "total_notes": len(res.playability.notes),
        "copied_phrases": res.copied_phrases,
        "kiai_ratio": round(res.kiai_ratio, 3),
        "adjusted_rows": res.playability.adjusted_rows,
        "dropped_notes": res.playability.dropped_notes,
        "min_col_interval_ms": round(res.playability.min_col_interval_ms, 1),
        "left_ratio": round(res.playability.final_left_ratio, 3),
        "max_anchor_seen": res.playability.max_anchor_seen,
        "jack_metrics": {
            "jack_note_ratio": round(res.jack_metrics.jack_note_ratio, 3),
            "single": res.jack_metrics.single_count,
            "jump": res.jack_metrics.jump_count,
            "hand": res.jack_metrics.hand_count,
            "quad": res.jack_metrics.quad_count,
        },
    }
    _ = asdict(res.jack_metrics)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
