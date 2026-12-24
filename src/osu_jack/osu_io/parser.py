"""Parser for .osu beatmap files (focused on osu!mania fidelity)."""

from __future__ import annotations

import re
from pathlib import Path

from .models import BeatmapData, HitObject, TimingPoint

_FORMAT_RE = re.compile(r"^osu file format v(\d+)")
_SECTION_RE = re.compile(r"^\[([A-Za-z0-9_]+)\]$")

_KV_SECTIONS = {"General", "Editor", "Metadata", "Difficulty", "Colours"}


def x_to_column(x: int, key_count: int = 4) -> int:
    """Converts osu! x-coordinate (0..512) to 0-indexed mania column."""
    if key_count <= 0:
        raise ValueError(f"key_count must be positive, got {key_count}")
    col = int(x * key_count // 512)
    return min(key_count - 1, max(0, col))


def _split_kv(line: str) -> tuple[str, str] | None:
    if ":" not in line:
        return None
    key, val = line.split(":", 1)
    # Metadata/General may or may not have a space after ':'
    return key.strip(), val.lstrip(" ")


def _parse_timing_point(line: str) -> TimingPoint:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        raise ValueError(f"Invalid TimingPoint line: {line!r}")
    time = float(parts[0])
    beat_length = float(parts[1])
    meter = int(float(parts[2])) if len(parts) > 2 and parts[2] else 4
    sample_set = int(float(parts[3])) if len(parts) > 3 and parts[3] else 2
    sample_index = int(float(parts[4])) if len(parts) > 4 and parts[4] else 0
    volume = int(float(parts[5])) if len(parts) > 5 and parts[5] else 70
    uninherited = bool(int(float(parts[6]))) if len(parts) > 6 and parts[6] else (beat_length > 0)
    effects = int(float(parts[7])) if len(parts) > 7 and parts[7] else 0
    return TimingPoint(
        time=time,
        beat_length=beat_length,
        meter=meter,
        sample_set=sample_set,
        sample_index=sample_index,
        volume=volume,
        uninherited=uninherited,
        effects=effects,
    )


def _parse_hit_object(line: str, key_count: int) -> HitObject:
    parts = line.split(",")
    if len(parts) < 5:
        raise ValueError(f"Invalid HitObject line: {line!r}")
    x = round(float(parts[0]))
    y = round(float(parts[1]))
    time = round(float(parts[2]))
    obj_type = int(parts[3])
    hit_sound = int(parts[4])

    end_time: int | None = None
    hit_sample = "0:0:0:0:"

    if obj_type & 128:
        # Mania hold note: x,y,time,type,hitSound,endTime:hitSample
        tail = parts[5] if len(parts) > 5 else f"{time}:0:0:0:0:"
        if ":" in tail:
            end_str, sample_rest = tail.split(":", 1)
            end_time = round(float(end_str))
            hit_sample = sample_rest
        elif tail:
            end_time = round(float(tail))
    else:
        if len(parts) > 5 and parts[5]:
            hit_sample = ",".join(parts[5:])

    col = x_to_column(x, key_count)
    return HitObject(
        x=x,
        y=y,
        time=time,
        obj_type=obj_type,
        hit_sound=hit_sound,
        end_time=end_time,
        hit_sample=hit_sample,
        column=col,
    )


def parse_osu_text(text: str) -> BeatmapData:
    """Parses raw .osu file text into a BeatmapData object."""
    beatmap = BeatmapData()
    current_section: str | None = None
    raw_hit_object_lines: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if current_section is None:
            fmt_match = _FORMAT_RE.match(line)
            if fmt_match:
                beatmap.format_version = int(fmt_match.group(1))
                continue

        sec_match = _SECTION_RE.match(line)
        if sec_match:
            current_section = sec_match.group(1)
            continue

        if line.startswith("//") and current_section != "Events":
            continue

        if current_section in _KV_SECTIONS:
            kv = _split_kv(line)
            if kv is None:
                continue
            k, v = kv
            if current_section == "General":
                beatmap.general[k] = v
            elif current_section == "Editor":
                beatmap.editor[k] = v
            elif current_section == "Metadata":
                beatmap.metadata[k] = v
            elif current_section == "Difficulty":
                beatmap.difficulty[k] = v
            elif current_section == "Colours":
                beatmap.colours[k] = v
        elif current_section == "Events":
            beatmap.events.append(line)
        elif current_section == "TimingPoints":
            beatmap.timing_points.append(_parse_timing_point(line))
        elif current_section == "HitObjects":
            raw_hit_object_lines.append(line)

    key_count = beatmap.key_count
    beatmap.hit_objects = [_parse_hit_object(line, key_count) for line in raw_hit_object_lines]
    beatmap.hit_objects.sort(key=lambda obj: (obj.time, obj.column))
    return beatmap


def parse_osu_file(path: Path | str) -> BeatmapData:
    """Reads and parses a .osu file from disk."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    return parse_osu_text(text)
