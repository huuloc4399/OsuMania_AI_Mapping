"""CLI script: Cache 4K metrics from osu!lazer and export a curated Jack dataset."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import yaml
from tqdm import tqdm

from osu_jack.osu_io.lazer import (
    build_metrics_cache,
    export_lazer_manifest,
    select_and_export_from_cache,
)


def _package_zip(source_dir: Path, zip_path: Path) -> None:
    files = [p for p in source_dir.rglob("*") if p.is_file()]
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in tqdm(files, desc=f"Zipping -> {zip_path.name}"):
            arcname = Path(source_dir.name) / file_path.relative_to(source_dir)
            zf.write(file_path, arcname=str(arcname))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and curate 4K Jack maps from osu!lazer.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--lazer-dir", type=Path, default=None)
    parser.add_argument(
        "--extractor-exe",
        type=Path,
        default=Path("tools/lazer_extract/bin/Release/net8.0/lazer_extract.exe"),
    )
    parser.add_argument(
        "--raw-manifest",
        type=Path,
        default=Path("data/lazer_mania4k_manifest.jsonl"),
    )
    parser.add_argument(
        "--metrics-cache",
        type=Path,
        default=Path("data/all_4k_metrics.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/filtered_jack"))
    parser.add_argument(
        "--zip-out",
        type=Path,
        default=None,
        help="Optional output .zip archive for uploading to Google Drive (e.g. data/filtered_jack.zip).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report stats without copying files.")
    parser.add_argument(
        "--rebuild-realm",
        action="store_true",
        help="Re-scan client.realm even if --raw-manifest already exists.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Re-parse all .osu files even if --metrics-cache already exists.",
    )
    args = parser.parse_args()

    cfg_dict = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    lazer_dir = args.lazer_dir
    if lazer_dir is None and cfg_dict.get("osu_lazer", {}).get("storage_path"):
        lazer_dir = Path(cfg_dict["osu_lazer"]["storage_path"])

    if args.rebuild_realm or not args.raw_manifest.exists():
        print(f"[1/3] Scanning osu!lazer Realm database -> {args.raw_manifest}")
        export_lazer_manifest(
            extractor_exe=args.extractor_exe,
            manifest_out=args.raw_manifest,
            lazer_dir=lazer_dir,
        )
    else:
        print(f"[1/3] Reusing existing Realm manifest: {args.raw_manifest}")

    if args.rebuild_cache or not args.metrics_cache.exists():
        print(f"[2/3] Building 4K metrics cache -> {args.metrics_cache}")
        cache_stats = build_metrics_cache(args.raw_manifest, args.metrics_cache)
        print("Cache stats:", json.dumps(cache_stats))
    else:
        print(f"[2/3] Reusing existing metrics cache: {args.metrics_cache}")

    print(f"[3/3] Selecting & exporting Jack dataset (dry_run={args.dry_run}) -> {args.output_dir}")
    stats = select_and_export_from_cache(
        cache_path=args.metrics_cache,
        output_dir=args.output_dir,
        cfg=cfg_dict,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if args.zip_out is not None and not args.dry_run:
        _package_zip(args.output_dir, args.zip_out)
        size_mb = args.zip_out.stat().st_size / (1024 * 1024)
        print(f"Packaged Colab archive: {args.zip_out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
