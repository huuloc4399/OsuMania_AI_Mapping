"""CLI script: Randomly generate N distinct 4K Jack .osz test beatmaps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from osu_jack.pipeline import generate_random_test_maps, load_model1, load_model2
from osu_jack.postprocess import PlayabilityConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate N random 4K Jack .osz test maps.")
    parser.add_argument("--model1", type=Path, default=Path("checkpoints/model1/best_onset.pt"))
    parser.add_argument("--model2", type=Path, default=Path("checkpoints/model2/best_pattern.pt"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--maps-cache-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/random_tests"))
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--sr-min", type=float, default=5.8)
    parser.add_argument("--sr-max", type=float, default=7.2)
    parser.add_argument("--jack-min", type=float, default=0.40)
    parser.add_argument("--jack-max", type=float, default=0.80)
    parser.add_argument("--temp-min", type=float, default=0.45)
    parser.add_argument("--temp-max", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=-1, help="-1 = random seed every run.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    post_cfg = m_cfg.get("postprocess", {})
    play_cfg = PlayabilityConfig.from_dict(m_cfg)
    snap_divs = tuple(int(d) for d in post_cfg.get("snap_divisors", [4, 8, 12]))

    model1 = load_model1(args.model1, device)
    model2, audio_window = load_model2(args.model2, device)

    stem_bal = tuple(float(x) for x in post_cfg.get("stem_balance", [1.0, 0.80, 1.20, 1.15]))
    summaries = generate_random_test_maps(
        manifest_path=args.manifest,
        maps_cache_dir=args.maps_cache_dir,
        dataset_dir=args.dataset_dir,
        output_dir=args.out_dir,
        model1=model1,
        model2=model2,
        audio_window=audio_window,
        count=args.count,
        splits=tuple(args.splits),
        sr_range=(args.sr_min, args.sr_max),
        jack_range=(args.jack_min, args.jack_max),
        temp_range=(args.temp_min, args.temp_max),
        onset_threshold=float(post_cfg.get("onset_threshold", 0.56)),
        top_k=int(post_cfg.get("top_k", 3)),
        snap_divisors=snap_divs,
        playability_cfg=play_cfg,
        stem_balance=stem_bal,
        kiai_sr_boost=float(post_cfg.get("kiai_sr_boost", 0.4)),
        kiai_density_boost=float(post_cfg.get("kiai_density_boost", 0.45)),
        kiai_smooth_steps=int(post_cfg.get("kiai_smooth_steps", 64)),
        kiai_min_steps=int(post_cfg.get("kiai_min_steps", 64)),
        kiai_min_gap_steps=int(post_cfg.get("kiai_min_gap_steps", 48)),
        kiai_chordjack_bias=float(post_cfg.get("kiai_chordjack_bias", 0.70)),
        phrase_steps=int(post_cfg.get("phrase_steps", 32)),
        phrase_similarity=float(post_cfg.get("phrase_similarity", 0.90)),
        phrase_preserve_prob=float(post_cfg.get("phrase_preserve_prob", 0.85)),
        phrase_tail_keep_steps=int(post_cfg.get("phrase_tail_keep_steps", 8)),
        seed=None if args.seed < 0 else args.seed,
    )
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
