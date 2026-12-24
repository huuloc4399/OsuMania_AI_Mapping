"""CLI script (Week 2): Batch 4-stem Demucs separation + beat-aligned Log-Mel cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from tqdm import tqdm

from osu_jack.audio.features import SpectrogramConfig, extract_and_cache_map
from osu_jack.audio.separator import DemucsSeparator


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 4-ch beat-aligned Log-Mel features.")
    parser.add_argument("--audio-config", type=Path, default=Path("configs/audio.yaml"))
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/filtered_jack"),
        help="Directory containing dataset_manifest.jsonl and exported songs.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/audio_cache"),
        help="Output directory for cached beat-aligned .npz tensors.",
    )
    parser.add_argument("--device", type=str, default=None, help="Override cuda/cpu.")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N maps (0 = all).")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.audio_config.read_text(encoding="utf-8"))
    demucs_cfg = cfg.get("demucs", {})
    grid_cfg = cfg.get("grid", {})
    cache_cfg = cfg.get("cache", {})

    spec_cfg = SpectrogramConfig.from_dict(cfg)
    separator = DemucsSeparator(
        model_name=demucs_cfg.get("model_name", "htdemucs"),
        device=args.device or demucs_cfg.get("device", "cuda"),
        shifts=int(demucs_cfg.get("shifts", 1)),
        overlap=float(demucs_cfg.get("overlap", 0.25)),
    )

    manifest_path = args.dataset_dir / "dataset_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"dataset_manifest.jsonl not found at {manifest_path}")

    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        records = records[: args.limit]

    audio_mel_dir = args.cache_dir / "audio_mel"
    map_cache_dir = args.cache_dir / "maps"
    errors_log = args.cache_dir / "errors.jsonl"

    ok = 0
    failed = 0
    subdivision = int(grid_cfg.get("subdivision", 8))
    snap_tol = float(grid_cfg.get("snap_tolerance_ratio", 0.5))
    dtype = str(cache_cfg.get("dtype", "float16"))
    save_audio_mel = bool(cache_cfg.get("save_audio_mel", True))

    for rec in tqdm(records, desc="Extracting 4-ch features"):
        try:
            extract_and_cache_map(
                record=rec,
                dataset_root=args.dataset_dir,
                audio_mel_dir=audio_mel_dir,
                map_cache_dir=map_cache_dir,
                separator=separator,
                spec_cfg=spec_cfg,
                subdivision=subdivision,
                snap_tolerance_ratio=snap_tol,
                dtype=dtype,
                save_audio_mel=save_audio_mel,
            )
            ok += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            errors_log.parent.mkdir(parents=True, exist_ok=True)
            with errors_log.open("a", encoding="utf-8") as err_fh:
                err_fh.write(
                    json.dumps(
                        {
                            "osu_hash": rec.get("osu_hash"),
                            "title": rec.get("title"),
                            "error": repr(exc),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    print(f"Done. Cached: {ok}, Failed: {failed}, Output: {map_cache_dir}")


if __name__ == "__main__":
    main()
