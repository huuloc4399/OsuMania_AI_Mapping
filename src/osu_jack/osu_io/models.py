"""Data models for osu! beatmap files."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class TimingPoint:
    """Represents a single entry in the [TimingPoints] section."""

    time: float
    beat_length: float
    meter: int = 4
    sample_set: int = 2
    sample_index: int = 0
    volume: int = 70
    uninherited: bool = True
    effects: int = 0

    @property
    def bpm(self) -> float | None:
        """Returns BPM for uninherited (red) timing points."""
        if not self.uninherited or self.beat_length <= 0:
            return None
        return 60000.0 / self.beat_length


@dataclass(slots=True)
class HitObject:
    """Represents a single hit object in osu!mania."""

    x: int
    y: int
    time: int
    obj_type: int
    hit_sound: int = 0
    end_time: int | None = None
    hit_sample: str = "0:0:0:0:"
    column: int = 0

    @property
    def is_long_note(self) -> bool:
        return bool(self.obj_type & 128)


@dataclass
class BeatmapData:
    """Structured representation of a parsed .osu file."""

    format_version: int = 14
    general: dict[str, str] = field(default_factory=dict)
    editor: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
    difficulty: dict[str, str] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)
    colours: dict[str, str] = field(default_factory=dict)
    timing_points: list[TimingPoint] = field(default_factory=list)
    hit_objects: list[HitObject] = field(default_factory=list)

    @property
    def mode(self) -> int:
        return int(float(self.general.get("Mode", "0")))

    @property
    def key_count(self) -> int:
        return max(1, round(float(self.difficulty.get("CircleSize", "4"))))

    @property
    def audio_filename(self) -> str:
        return self.general.get("AudioFilename", "").strip()

    @property
    def uninherited_timing_points(self) -> list[TimingPoint]:
        red = [tp for tp in self.timing_points if tp.uninherited and tp.beat_length > 0]
        red.sort(key=lambda tp: tp.time)
        return red

    @property
    def primary_bpm(self) -> float | None:
        red = self.uninherited_timing_points
        if not red:
            return None
        if len(red) == 1 or not self.hit_objects:
            return red[0].bpm

        # Weight each BPM section by active duration up to the last hit object
        last_time = float(max(obj.end_time or obj.time for obj in self.hit_objects))
        durations: dict[float, float] = {}
        for i, tp in enumerate(red):
            start = tp.time
            end = red[i + 1].time if i + 1 < len(red) else max(last_time, start + tp.beat_length)
            dur = max(0.0, end - start)
            bpm = round(60000.0 / tp.beat_length, 3)
            durations[bpm] = durations.get(bpm, 0.0) + dur

        if not durations:
            return red[0].bpm
        return max(durations.items(), key=lambda kv: kv[1])[0]
