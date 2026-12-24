"""Writer and .osz packager for osu!mania beatmaps."""

from __future__ import annotations

import zipfile
from collections.abc import Iterable
from pathlib import Path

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


def package_osz(
    osu_paths: list[Path],
    audio_path: Path,
    output_osz: Path,
    extra_files: list[Path] | None = None,
) -> Path:
    """Packages .osu file(s) and audio into a .osz archive ready for osu!."""
    output_osz.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_osz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(audio_path, arcname=audio_path.name)
        for osu_file in osu_paths:
            zf.write(osu_file, arcname=osu_file.name)
        for extra in extra_files or []:
            if extra.exists():
                zf.write(extra, arcname=extra.name)
    return output_osz
