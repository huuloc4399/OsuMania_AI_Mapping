"""Writer and .osz packager for osu!mania beatmaps."""

from __future__ import annotations

import tempfile
import zipfile
from collections.abc import Iterable
from pathlib import Path

from .lazer import sanitize_filename
from .models import BeatmapData, HitObject, TimingPoint


def column_to_x(col: int, key_count: int = 4) -> int:
    """Converts a 0-indexed column to standard osu!mania x-coordinate."""
    if not (0 <= col < key_count):
        raise ValueError(f"Column {col} out of range for {key_count}K")
    return int((col + 0.5) * 512 / key_count)


def _fmt_num(val: float) -> str:
    if float(val).is_integer():
        return str(int(val))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def _format_timing_point(tp: TimingPoint) -> str:
    return (
        f"{_fmt_num(tp.time)},{_fmt_num(tp.beat_length)},{tp.meter},"
        f"{tp.sample_set},{tp.sample_index},{tp.volume},"
        f"{1 if tp.uninherited else 0},{tp.effects}"
    )


def _format_hit_object(obj: HitObject) -> str:
    if obj.is_long_note:
        end_t = obj.end_time if obj.end_time is not None else obj.time
        return f"{obj.x},{obj.y},{obj.time},{obj.obj_type},{obj.hit_sound},{end_t}:{obj.hit_sample}"
    return f"{obj.x},{obj.y},{obj.time},{obj.obj_type},{obj.hit_sound},{obj.hit_sample}"


def write_osu_text(beatmap: BeatmapData) -> str:
    """Serializes a BeatmapData object into .osu file text."""
    lines: list[str] = [f"osu file format v{beatmap.format_version}", ""]

    def _emit_kv(section: str, data: dict[str, str], space_after_colon: bool) -> None:
        if not data and section in {"Editor", "Colours"}:
            return
        lines.append(f"[{section}]")
        sep = ": " if space_after_colon else ":"
        for k, v in data.items():
            lines.append(f"{k}{sep}{v}")
        lines.append("")

    _emit_kv("General", beatmap.general, True)
    _emit_kv("Editor", beatmap.editor, True)
    _emit_kv("Metadata", beatmap.metadata, False)
    _emit_kv("Difficulty", beatmap.difficulty, False)

    lines.append("[Events]")
    lines.extend(beatmap.events)
    lines.append("")

    _emit_kv("Colours", beatmap.colours, True)

    lines.append("[TimingPoints]")
    for tp in beatmap.timing_points:
        lines.append(_format_timing_point(tp))
    lines.append("")

    lines.append("[HitObjects]")
    for obj in beatmap.hit_objects:
        lines.append(_format_hit_object(obj))
    lines.append("")

    return "\n".join(lines)


def write_osu_file(beatmap: BeatmapData, path: Path | str) -> Path:
    """Writes a BeatmapData object to a .osu file (UTF-8)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(write_osu_text(beatmap), encoding="utf-8")
    return out


def build_mania_4k_beatmap(
    notes: Iterable[tuple[int, int]],
    audio_filename: str,
    bpm: float,
    offset_ms: float = 0.0,
    title: str = "AI Generated",
    artist: str = "Unknown",
    creator: str = "osu-jack-ai",
    version: str = "Jack 4K",
    od: float = 8.0,
    hp: float = 8.0,
) -> BeatmapData:
    """Builds a clean osu!mania 4K Rice beatmap from (time_ms, col) pairs."""
    if bpm <= 0:
        raise ValueError(f"BPM must be positive, got {bpm}")
    beat_length = 60000.0 / bpm

    hit_objects: list[HitObject] = []
    seen: set[tuple[int, int]] = set()
    for t_ms, col in sorted((round(t), int(c)) for t, c in notes):
        if (t_ms, col) in seen:
            continue
        seen.add((t_ms, col))
        hit_objects.append(
            HitObject(
                x=column_to_x(col, 4),
                y=192,
                time=t_ms,
                obj_type=1,
                hit_sound=0,
                end_time=None,
                hit_sample="0:0:0:0:",
                column=col,
            )
        )

    return BeatmapData(
        format_version=14,
        general={
            "AudioFilename": audio_filename,
            "AudioLeadIn": "0",
            "PreviewTime": "-1",
            "Countdown": "0",
            "SampleSet": "Soft",
            "StackLeniency": "0.7",
            "Mode": "3",
            "LetterboxInBreaks": "0",
            "SpecialStyle": "0",
            "WidescreenStoryboard": "0",
        },
        metadata={
            "Title": title,
            "TitleUnicode": title,
            "Artist": artist,
            "ArtistUnicode": artist,
            "Creator": creator,
            "Version": version,
            "Source": "",
            "Tags": "ai jack 4k",
            "BeatmapID": "0",
            "BeatmapSetID": "-1",
        },
        difficulty={
            "HPDrainRate": _fmt_num(hp),
            "CircleSize": "4",
            "OverallDifficulty": _fmt_num(od),
            "ApproachRate": "5",
            "SliderMultiplier": "1.4",
            "SliderTickRate": "1",
        },
        events=["//Background and Video events", "//Break Periods", "//Storyboard Layer 0 (Background)"],
        timing_points=[
            TimingPoint(
                time=offset_ms,
                beat_length=beat_length,
                meter=4,
                sample_set=2,
                sample_index=0,
                volume=70,
                uninherited=True,
                effects=0,
            )
        ],
        hit_objects=hit_objects,
    )


def list_osz_difficulties(osz_path: Path) -> list[str]:
    """Returns difficulty Version names of all .osu charts inside an existing .osz archive."""
    if not osz_path.is_file():
        return []
    versions: list[str] = []
    try:
        with zipfile.ZipFile(osz_path, "r") as zf:
            for name in zf.namelist():
                if not name.lower().endswith(".osu"):
                    continue
                text = zf.read(name).decode("utf-8", errors="replace")
                ver = Path(name).stem
                for line in text.splitlines():
                    if line.startswith("Version:"):
                        ver = line.split(":", 1)[1].strip() or ver
                        break
                versions.append(ver)
    except (zipfile.BadZipFile, OSError):
        return []
    return versions


def package_osz(
    osu_paths: list[Path],
    audio_path: Path,
    output_osz: Path,
    extra_files: list[Path] | None = None,
) -> Path:
    """Packages .osu file(s) and audio into a .osz archive ready for osu!."""
    output_osz.parent.mkdir(parents=True, exist_ok=True)
    tmp_osz = output_osz.with_suffix(".osz.tmp")
    with zipfile.ZipFile(tmp_osz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(audio_path, arcname=audio_path.name)
        for osu_file in osu_paths:
            zf.write(osu_file, arcname=osu_file.name)
        for extra in extra_files or []:
            if extra.exists():
                zf.write(extra, arcname=extra.name)
    tmp_osz.replace(output_osz)
    return output_osz


def _extract_matching_osu_diffs(
    existing_osz: Path,
    audio_path: Path,
    dest_dir: Path,
) -> tuple[list[Path], set[str], set[str]]:
    """Extracts existing .osu files when existing_osz matches audio_path (same song)."""
    if not existing_osz.is_file() or not audio_path.is_file():
        return [], set(), set()
    try:
        audio_size = audio_path.stat().st_size
        with zipfile.ZipFile(existing_osz, "r") as zf:
            infos = {info.filename: info for info in zf.infolist()}
            audio_info = infos.get(audio_path.name)
            if audio_info is None or audio_info.file_size != audio_size:
                return [], set(), set()

            kept_paths: list[Path] = []
            used_versions: set[str] = set()
            used_names: set[str] = set()
            for info in zf.infolist():
                name = info.filename
                if not name.lower().endswith(".osu"):
                    continue
                raw = zf.read(name)
                text = raw.decode("utf-8", errors="replace")
                for line in text.splitlines():
                    if line.startswith("Version:"):
                        ver = line.split(":", 1)[1].strip()
                        if ver:
                            used_versions.add(ver.lower())
                        break
                safe_base = Path(name).name
                out_file = dest_dir / safe_base
                out_file.write_bytes(raw)
                kept_paths.append(out_file)
                used_names.add(safe_base.lower())
            return kept_paths, used_versions, used_names
    except (zipfile.BadZipFile, OSError):
        return [], set(), set()


def package_or_merge_osz(
    beatmap: BeatmapData,
    audio_path: Path,
    out_osz: Path,
    osu_stem: str | None = None,
    merge_existing: bool = False,
) -> Path:
    """Writes beatmap .osu and packages it into out_osz, optionally merging same-song diffs."""
    stem = osu_stem or beatmap.metadata.get("Title") or audio_path.stem
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        kept_paths: list[Path] = []
        used_versions: set[str] = set()
        used_names: set[str] = set()
        if merge_existing:
            kept_paths, used_versions, used_names = _extract_matching_osu_diffs(
                out_osz, audio_path, tmp_dir
            )

        base_ver = (beatmap.metadata.get("Version") or "AI-Jack").strip()
        unique_ver = base_ver
        suffix = 2
        while unique_ver.lower() in used_versions:
            unique_ver = f"{base_ver} #{suffix}"
            suffix += 1
        beatmap.metadata["Version"] = unique_ver

        base_name = sanitize_filename(f"{stem} [{unique_ver}]") or "AI_Jack"
        osu_name = f"{base_name}.osu"
        name_idx = 2
        while osu_name.lower() in used_names:
            osu_name = f"{base_name}_{name_idx}.osu"
            name_idx += 1

        osu_path = tmp_dir / osu_name
        write_osu_file(beatmap, osu_path)
        return package_osz([*kept_paths, osu_path], audio_path, out_osz)
