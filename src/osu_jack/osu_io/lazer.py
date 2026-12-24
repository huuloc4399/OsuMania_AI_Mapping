"""Batch extractor and curated dataset selector for osu!lazer Realm storage."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .jack_metrics import JackFilterConfig, compute_jack_metrics
from .parser import parse_osu_file

_INVALID_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_RATE_TAG_RE = re.compile(r"(?:\[?\b\d\.\d+x\]?|\[x\d\.\d+\]|\bx\d\.\d+\b)", re.IGNORECASE)


def sanitize_filename(name: str, max_len: int = 80) -> str:
    cleaned = _INVALID_CHARS_RE.sub("_", name).strip(" .")
    truncated = cleaned[:max_len].strip(" .")
    return truncated or "untitled"


def resolve_lazer_hash_path(lazer_dir: Path, file_hash: str) -> Path:
    """Resolves an osu!lazer content-addressed file path from its SHA-256 hash."""
    h = file_hash.strip().lower()
    if len(h) < 3:
        raise ValueError(f"Invalid osu!lazer hash: {file_hash!r}")
    return lazer_dir / "files" / h[0] / h[:2] / h


def export_lazer_manifest(
    extractor_exe: Path,
    manifest_out: Path,
    lazer_dir: Path | None = None,
) -> Path:
    """Runs the .NET Realm reader to dump mania 4K BeatmapSets into a JSONL manifest."""
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(extractor_exe), "--out", str(manifest_out)]
    if lazer_dir is not None:
        cmd.extend(["--lazer-dir", str(lazer_dir)])

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"lazer_extract failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
        )
    return manifest_out


def _scan_single_beatmap(task: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any] | None:
    set_rec, bm_meta = task
    lazer_dir = Path(set_rec["lazer_dir"])
    osu_hash = (bm_meta.get("hash") or "").lower()
    if not osu_hash:
        return None

    osu_src = resolve_lazer_hash_path(lazer_dir, osu_hash)
    if not osu_src.exists():
        return {"status": "missing_osu_blob", "osu_hash": osu_hash}

    try:
        parsed = parse_osu_file(osu_src)
    except (OSError, ValueError):
        return {"status": "parse_error", "osu_hash": osu_hash}

    metrics = compute_jack_metrics(parsed, JackFilterConfig(min_notes=1, min_jack_density=0.0))

    file_map = {
        f["filename"].replace("\\", "/").lower(): f["hash"]
        for f in set_rec.get("files", [])
    }
    hash_to_name = {f["hash"].lower(): f["filename"] for f in set_rec.get("files", [])}

    audio_name = parsed.audio_filename.replace("\\", "/").lower()
    audio_hash = file_map.get(audio_name)
    if not audio_hash:
        return {"status": "missing_audio_ref", "osu_hash": osu_hash}

    audio_src = resolve_lazer_hash_path(lazer_dir, audio_hash)
    if not audio_src.exists():
        return {"status": "missing_audio_blob", "osu_hash": osu_hash}

    red_bpms = {round(tp.bpm, 1) for tp in parsed.uninherited_timing_points if tp.bpm}
    rows = (
        metrics.single_count + metrics.jump_count + metrics.hand_count + metrics.quad_count
    )
    stream_row_ratio = (metrics.single_count / rows) if rows > 0 else 0.0

    return {
        "status": "ok",
        "set_id": set_rec["set_id"],
        "online_set_id": set_rec.get("online_set_id", -1),
        "lazer_dir": str(lazer_dir),
        "osu_hash": osu_hash,
        "osu_orig_name": hash_to_name.get(osu_hash, f"{osu_hash[:12]}.osu"),
        "audio_hash": audio_hash,
        "audio_ext": Path(parsed.audio_filename).suffix.lower() or ".mp3",
        "audio_size_bytes": audio_src.stat().st_size,
        "title": bm_meta.get("title") or parsed.metadata.get("Title", ""),
        "artist": bm_meta.get("artist") or parsed.metadata.get("Artist", ""),
        "creator": bm_meta.get("creator") or parsed.metadata.get("Creator", ""),
        "difficulty_name": bm_meta.get("difficulty_name") or parsed.metadata.get("Version", ""),
        "star_rating": bm_meta.get("star_rating"),
        "mode": parsed.mode,
        "key_count": parsed.key_count,
        "is_single_bpm": len(red_bpms) <= 1,
        "distinct_bpms": len(red_bpms),
        "stream_row_ratio": stream_row_ratio,
        "metrics": asdict(metrics),
    }


def build_metrics_cache(
    manifest_path: Path,
    cache_out: Path,
    max_workers: int = 8,
) -> dict[str, int]:
    """Scans all 4K beatmaps in parallel and caches structural/Jack metrics to JSONL."""
    tasks: list[tuple[dict[str, Any], dict[str, Any]]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            set_rec = json.loads(line)
            for bm_meta in set_rec.get("beatmaps", []):
                tasks.append((set_rec, bm_meta))

    cache_out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {"total": len(tasks), "ok": 0}
    with (
        cache_out.open("w", encoding="utf-8") as out_fh,
        ThreadPoolExecutor(max_workers=max_workers) as pool,
    ):
        for res in tqdm(
            pool.map(_scan_single_beatmap, tasks, chunksize=32),
            total=len(tasks),
            desc="Scanning .osu files",
        ):
            if res is None:
                continue
            st = res["status"]
            counts[st] = counts.get(st, 0) + 1
            if st == "ok":
                out_fh.write(json.dumps(res, ensure_ascii=False) + "\n")
    return counts


def select_and_export_from_cache(
    cache_path: Path,
    output_dir: Path,
    cfg: dict[str, Any],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Filters cached 4K metrics and exports a curated Jack dataset for Colab."""
    flt_cfg = JackFilterConfig.from_dict(cfg)
    cur = cfg.get("curation", {})
    single_bpm_only = bool(cur.get("single_bpm_only", False))
    min_sr = float(cur.get("min_star_rating", 0.0))
    max_sr = float(cur.get("max_star_rating", 99.0))
    exclude_rate_edits = bool(cur.get("exclude_rate_edits", False))
    max_maps_per_audio = int(cur.get("max_maps_per_audio", 2))
    max_total_maps = int(cur.get("max_total_maps", 1000))

    reject_reasons: dict[str, int] = {}
    candidates: list[dict[str, Any]] = []
    scanned = 0

    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            rec = json.loads(line)
            m = rec["metrics"]
            sr = rec.get("star_rating") or 0.0

            reason = ""
            if rec["mode"] != flt_cfg.mode:
                reason = "mode"
            elif rec["key_count"] != flt_cfg.key_count:
                reason = "keys"
            elif m["total_notes"] < flt_cfg.min_notes:
                reason = "notes"
            elif m["ln_ratio"] > flt_cfg.max_ln_ratio:
                reason = "ln_ratio"
            elif single_bpm_only and not rec.get("is_single_bpm", True):
                reason = "multi_bpm"
            elif not (flt_cfg.min_bpm <= m["primary_bpm"] <= flt_cfg.max_bpm):
                reason = "bpm"
            elif m["jack_note_ratio"] < flt_cfg.min_jack_density:
                reason = "jack_density"
            elif rec.get("stream_row_ratio", 0.0) > flt_cfg.max_stream_ratio:
                reason = "stream_ratio"
            elif not (min_sr <= sr <= max_sr):
                reason = "star_rating"
            elif exclude_rate_edits and _RATE_TAG_RE.search(rec.get("difficulty_name", "")):
                reason = "rate_edit"

            if reason:
                reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
                continue
            candidates.append(rec)

    # Prefer original (non-rate) diffs and stronger Jack density when capping per audio / total
    candidates.sort(
        key=lambda r: (
            0 if not _RATE_TAG_RE.search(r.get("difficulty_name", "")) else 1,
            -r["metrics"]["jack_note_ratio"],
            -(r.get("star_rating") or 0.0),
        )
    )

    selected_pool: list[dict[str, Any]] = []
    audio_counts: dict[str, int] = {}

    for rec in candidates:
        ah = rec["audio_hash"]
        if max_maps_per_audio > 0 and audio_counts.get(ah, 0) >= max_maps_per_audio:
            reject_reasons["audio_cap"] = reject_reasons.get("audio_cap", 0) + 1
            continue
        selected_pool.append(rec)
        audio_counts[ah] = audio_counts.get(ah, 0) + 1

    # Stratified selection across star rating so low/mid/high SR Jack maps stay balanced
    if max_total_maps > 0 and len(selected_pool) > max_total_maps:
        selected_pool.sort(
            key=lambda r: (r.get("star_rating") or 0.0, r["metrics"]["jack_note_ratio"])
        )
        step = len(selected_pool) / max_total_maps
        selected = [selected_pool[int(i * step)] for i in range(max_total_maps)]
    else:
        selected = selected_pool

    unique_audios: dict[str, int] = {
        rec["audio_hash"]: rec["audio_size_bytes"] for rec in selected
    }
    total_audio_mb = sum(unique_audios.values()) / (1024 * 1024)

    def _assign_split(audio_hash: str) -> str:
        bucket = int(audio_hash[:8], 16) % 100
        if bucket < 85:
            return "train"
        if bucket < 95:
            return "val"
        return "test"

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        copied_audios: set[str] = set()
        manifest_out = output_dir / "dataset_manifest.jsonl"
        with manifest_out.open("w", encoding="utf-8") as out_fh:
            for rec in tqdm(selected, desc="Exporting curated dataset"):
                lazer_dir = Path(rec["lazer_dir"])
                osu_src = resolve_lazer_hash_path(lazer_dir, rec["osu_hash"])
                audio_src = resolve_lazer_hash_path(lazer_dir, rec["audio_hash"])

                set_folder_name = sanitize_filename(
                    f"{rec['online_set_id']}_{rec['set_id'][:8]}_{rec['artist']}_{rec['title']}"
                )
                set_out_dir = output_dir / set_folder_name
                set_out_dir.mkdir(parents=True, exist_ok=True)

                osu_filename = sanitize_filename(Path(rec["osu_orig_name"]).stem) + ".osu"
                audio_out_name = f"audio_{rec['audio_hash'][:12]}{rec['audio_ext']}"

                shutil.copy2(osu_src, set_out_dir / osu_filename)
                if rec["audio_hash"] not in copied_audios:
                    shutil.copy2(audio_src, set_out_dir / audio_out_name)
                    copied_audios.add(rec["audio_hash"])

                export_rec = {
                    "set_id": rec["set_id"],
                    "online_set_id": rec["online_set_id"],
                    "osu_hash": rec["osu_hash"],
                    "audio_hash": rec["audio_hash"],
                    "split": _assign_split(rec["audio_hash"]),
                    "osu_relpath": f"{set_folder_name}/{osu_filename}",
                    "audio_relpath": f"{set_folder_name}/{audio_out_name}",
                    "title": rec["title"],
                    "artist": rec["artist"],
                    "creator": rec["creator"],
                    "difficulty_name": rec["difficulty_name"],
                    "star_rating": rec["star_rating"],
                    "is_single_bpm": rec["is_single_bpm"],
                    "metrics": rec["metrics"],
                }
                out_fh.write(json.dumps(export_rec, ensure_ascii=False) + "\n")

    split_counts = {"train": 0, "val": 0, "test": 0}
    for rec in selected:
        split_counts[_assign_split(rec["audio_hash"])] += 1

    bpms = [r["metrics"]["primary_bpm"] for r in selected]
    jacks = [r["metrics"]["jack_note_ratio"] for r in selected]
    srs = [r["star_rating"] for r in selected if r.get("star_rating") is not None]

    return {
        "maps_scanned": scanned,
        "candidates_before_cap": len(candidates),
        "maps_selected": len(selected),
        "unique_audio_files": len(unique_audios),
        "estimated_audio_mb": round(total_audio_mb, 2),
        "split_counts": split_counts,
        "bpm_range": [round(min(bpms), 1), round(max(bpms), 1)] if bpms else [],
        "jack_ratio_range": [round(min(jacks), 3), round(max(jacks), 3)] if jacks else [],
        "star_rating_range": [round(min(srs), 2), round(max(srs), 2)] if srs else [],
        "reject_reasons": reject_reasons,
    }
