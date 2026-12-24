"""Jack pattern density and beatmap filtering metrics for osu!mania 4K."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .models import BeatmapData


@dataclass(slots=True)
class JackFilterConfig:
    """Thresholds for filtering 4K Jack candidate maps."""

    mode: int = 3
    key_count: int = 4
    max_ln_ratio: float = 0.05
    min_notes: int = 150
    min_bpm: float = 110.0
    max_bpm: float = 240.0
    max_jack_beats: float = 0.26
    max_jack_ms: float = 210.0
    min_jack_ms: float = 40.0
    min_jack_density: float = 0.20
    max_stream_ratio: float = 0.65

    @classmethod
    def from_dict(cls, cfg: dict) -> JackFilterConfig:
        flt = cfg.get("filter", {})
        jm = cfg.get("jack_metrics", {})
        return cls(
            mode=int(flt.get("mode", cls.mode)),
            key_count=int(flt.get("key_count", cls.key_count)),
            max_ln_ratio=float(flt.get("max_ln_ratio", cls.max_ln_ratio)),
            min_notes=int(flt.get("min_notes", cls.min_notes)),
            min_bpm=float(flt.get("min_bpm", cls.min_bpm)),
            max_bpm=float(flt.get("max_bpm", cls.max_bpm)),
            max_jack_beats=float(jm.get("max_jack_beats", cls.max_jack_beats)),
            max_jack_ms=float(jm.get("max_jack_ms", cls.max_jack_ms)),
            min_jack_ms=float(jm.get("min_jack_ms", cls.min_jack_ms)),
            min_jack_density=float(jm.get("min_jack_density", cls.min_jack_density)),
            max_stream_ratio=float(jm.get("max_stream_ratio", cls.max_stream_ratio)),
        )


@dataclass(slots=True)
class JackMetrics:
    """Computed statistics describing Jack density and playability properties."""

    total_notes: int
    rice_notes: int
    ln_notes: int
    ln_ratio: float
    duration_sec: float
    nps: float
    primary_bpm: float
    bpm_min: float
    bpm_max: float
    jack_pair_count: int
    jack_note_ratio: float
    max_anchor_len: int
    single_count: int
    jump_count: int
    hand_count: int
    quad_count: int
    left_ratio: float
    is_jack_candidate: bool
    reject_reason: str = ""


def compute_jack_metrics(
    beatmap: BeatmapData,
    cfg: JackFilterConfig | None = None,
) -> JackMetrics:
    """Computes Jack density and structural metrics for a parsed BeatmapData."""
    if cfg is None:
        cfg = JackFilterConfig()

    objs = beatmap.hit_objects
    total_notes = len(objs)
    ln_notes = sum(1 for o in objs if o.is_long_note)
    rice_notes = total_notes - ln_notes
    ln_ratio = (ln_notes / total_notes) if total_notes > 0 else 0.0

    red = beatmap.uninherited_timing_points
    bpms = [tp.bpm for tp in red if tp.bpm is not None]
    primary_bpm = beatmap.primary_bpm or 0.0
    bpm_min = min(bpms) if bpms else 0.0
    bpm_max = max(bpms) if bpms else 0.0

    if total_notes >= 2:
        duration_sec = max(0.001, (objs[-1].time - objs[0].time) / 1000.0)
    else:
        duration_sec = 0.0
    nps = (total_notes / duration_sec) if duration_sec > 0 else 0.0

    # Fast lookup for active beat_length at timestamp t
    red_times = [tp.time for tp in red]
    red_beat_lengths = [tp.beat_length for tp in red]

    def beat_length_at(t_ms: float) -> float:
        if not red_times:
            return 60000.0 / 150.0
        idx = bisect_right(red_times, t_ms) - 1
        idx = max(idx, 0)
        return red_beat_lengths[idx]

    # Per-column Jack detection
    col_notes: list[list[tuple[int, int]]] = [[] for _ in range(max(4, beatmap.key_count))]
    for idx, obj in enumerate(objs):
        if 0 <= obj.column < len(col_notes):
            col_notes[obj.column].append((obj.time, idx))

    jack_note_indices: set[int] = set()
    jack_pair_count = 0
    max_anchor_len = 1 if total_notes > 0 else 0

    for c_list in col_notes:
        if len(c_list) < 2:
            continue
        cur_anchor = 1
        for i in range(1, len(c_list)):
            t_prev, idx_prev = c_list[i - 1]
            t_curr, idx_curr = c_list[i]
            dt_ms = float(t_curr - t_prev)
            bl = beat_length_at(float(t_prev))
            dt_beats = dt_ms / bl if bl > 0 else 999.0

            is_jack = (
                cfg.min_jack_ms <= dt_ms <= cfg.max_jack_ms
                and dt_beats <= cfg.max_jack_beats
            )
            if is_jack:
                jack_pair_count += 1
                jack_note_indices.add(idx_prev)
                jack_note_indices.add(idx_curr)
                cur_anchor += 1
                max_anchor_len = max(max_anchor_len, cur_anchor)
            else:
                cur_anchor = 1

    jack_note_ratio = (len(jack_note_indices) / total_notes) if total_notes > 0 else 0.0

    # Group simultaneous notes (within 2ms tolerance) into rows to measure chord distribution
    rows: list[set[int]] = []
    cur_time: int | None = None
    cur_cols: set[int] = set()
    for obj in objs:
        if cur_time is None or abs(obj.time - cur_time) <= 2:
            if cur_time is None:
                cur_time = obj.time
            cur_cols.add(obj.column)
        else:
            rows.append(cur_cols)
            cur_time = obj.time
            cur_cols = {obj.column}
    if cur_cols:
        rows.append(cur_cols)

    single_count = sum(1 for r in rows if len(r) == 1)
    jump_count = sum(1 for r in rows if len(r) == 2)
    hand_count = sum(1 for r in rows if len(r) == 3)
    quad_count = sum(1 for r in rows if len(r) >= 4)

    left_notes = sum(1 for o in objs if o.column in (0, 1))
    left_ratio = (left_notes / total_notes) if total_notes > 0 else 0.5
    stream_row_ratio = (single_count / len(rows)) if rows else 0.0

    # Validate candidate criteria
    reject_reason = ""
    if beatmap.mode != cfg.mode:
        reject_reason = f"mode={beatmap.mode} != {cfg.mode}"
    elif beatmap.key_count != cfg.key_count:
        reject_reason = f"keys={beatmap.key_count} != {cfg.key_count}"
    elif total_notes < cfg.min_notes:
        reject_reason = f"notes={total_notes} < {cfg.min_notes}"
    elif ln_ratio > cfg.max_ln_ratio:
        reject_reason = f"ln_ratio={ln_ratio:.3f} > {cfg.max_ln_ratio}"
    elif not (cfg.min_bpm <= primary_bpm <= cfg.max_bpm):
        reject_reason = f"bpm={primary_bpm:.1f} outside [{cfg.min_bpm}, {cfg.max_bpm}]"
    elif jack_note_ratio < cfg.min_jack_density:
        reject_reason = f"jack_density={jack_note_ratio:.3f} < {cfg.min_jack_density}"
    elif stream_row_ratio > cfg.max_stream_ratio:
        reject_reason = f"stream_ratio={stream_row_ratio:.3f} > {cfg.max_stream_ratio}"

    return JackMetrics(
        total_notes=total_notes,
        rice_notes=rice_notes,
        ln_notes=ln_notes,
        ln_ratio=ln_ratio,
        duration_sec=duration_sec,
        nps=nps,
        primary_bpm=primary_bpm,
        bpm_min=bpm_min,
        bpm_max=bpm_max,
        jack_pair_count=jack_pair_count,
        jack_note_ratio=jack_note_ratio,
        max_anchor_len=max_anchor_len,
        single_count=single_count,
        jump_count=jump_count,
        hand_count=hand_count,
        quad_count=quad_count,
        left_ratio=left_ratio,
        is_jack_candidate=(reject_reason == ""),
        reject_reason=reject_reason,
    )
