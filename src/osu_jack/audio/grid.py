"""Beat-synchronous grid generation and hit-object label encoding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from osu_jack.osu_io.models import BeatmapData


@dataclass(slots=True)
class BeatGridData:
    """Grid timestamps and aligned 4K ground-truth labels for a beatmap."""

    grid_times_ms: np.ndarray  # float32 (N_steps,)
    step_dt_ms: np.ndarray     # float32 (N_steps,)
    labels_4bit: np.ndarray    # uint8 (N_steps,) bitmask 0..15
    density: np.ndarray        # uint8 (N_steps,) popcount 0..4
    mapped_notes: int
    dropped_notes: int
    collided_notes: int


def build_beat_grid(
    beatmap: BeatmapData,
    duration_ms: float | None = None,
    subdivision: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds beat-synchronous grid timestamps (1/subdivision beat) from [TimingPoints].

    Returns:
        grid_times_ms: float32 array of step timestamps in ms.
        step_dt_ms: float32 array of step durations in ms for each step.
    """
    if subdivision <= 0:
        raise ValueError(f"subdivision must be positive, got {subdivision}")

    red = beatmap.uninherited_timing_points
    if not red:
        raise ValueError("Beatmap has no uninherited [TimingPoints] to build beat grid")

    if duration_ms is None:
        if beatmap.hit_objects:
            last_note = max(o.end_time or o.time for o in beatmap.hit_objects)
            duration_ms = float(last_note + 2000)
        else:
            duration_ms = float(red[-1].time + 10000)

    # Start grid aligned to first red timing point, stepping backward to cover >= 0ms if needed
    first_tp = red[0]
    first_step_ms = first_tp.beat_length / subdivision
    start_t = first_tp.time
    while start_t - first_step_ms >= 0.0:
        start_t -= first_step_ms

    times: list[float] = []
    dts: list[float] = []

    for idx, tp in enumerate(red):
        seg_start = start_t if idx == 0 else tp.time
        seg_end = red[idx + 1].time if idx + 1 < len(red) else duration_ms
        if seg_end <= seg_start:
            continue

        step_ms = tp.beat_length / subdivision
        if step_ms <= 0:
            continue

        n_steps = int(np.floor((seg_end - seg_start) / step_ms)) + 1
        for k in range(n_steps):
            t = seg_start + k * step_ms
            if idx + 1 < len(red) and t >= red[idx + 1].time - 1e-3:
                break
            if t > duration_ms:
                break
            if t >= 0.0:
                times.append(t)
                dts.append(step_ms)

    return np.asarray(times, dtype=np.float32), np.asarray(dts, dtype=np.float32)


def encode_beatmap_to_grid(
    beatmap: BeatmapData,
    duration_ms: float | None = None,
    subdivision: int = 8,
    snap_tolerance_ratio: float = 0.5,
) -> BeatGridData:
    """Projects 4K Rice HitObjects onto a beat-synchronous grid."""
    grid_times, step_dts = build_beat_grid(
        beatmap=beatmap,
        duration_ms=duration_ms,
        subdivision=subdivision,
    )
    n_steps = len(grid_times)
    labels = np.zeros(n_steps, dtype=np.uint8)

    if n_steps == 0:
        return BeatGridData(
            grid_times_ms=grid_times,
            step_dt_ms=step_dts,
            labels_4bit=labels,
            density=np.zeros(0, dtype=np.uint8),
            mapped_notes=0,
            dropped_notes=len(beatmap.hit_objects),
            collided_notes=0,
        )

    mapped = 0
    dropped = 0
    collided = 0

    for obj in beatmap.hit_objects:
        if not (0 <= obj.column < 4):
            dropped += 1
            continue

        t = float(obj.time)
        pos = int(np.searchsorted(grid_times, t))
        candidates = []
        if pos > 0:
            candidates.append(pos - 1)
        if pos < n_steps:
            candidates.append(pos)

        best_idx = min(candidates, key=lambda idx: abs(float(grid_times[idx]) - t))
        tol_ms = max(2.0, float(step_dts[best_idx]) * snap_tolerance_ratio)
        if abs(float(grid_times[best_idx]) - t) > tol_ms:
            dropped += 1
            continue

        bit = 1 << obj.column
        if labels[best_idx] & bit:
            collided += 1
        else:
            labels[best_idx] |= bit
            mapped += 1

    # Popcount for 4-bit values (0..15)
    popcount_lut = np.array([(i).bit_count() for i in range(16)], dtype=np.uint8)
    density = popcount_lut[labels]

    return BeatGridData(
        grid_times_ms=grid_times,
        step_dt_ms=step_dts,
        labels_4bit=labels,
        density=density,
        mapped_notes=mapped,
        dropped_notes=dropped,
        collided_notes=collided,
    )


def align_mel_to_grid(
    mel_4ch: np.ndarray,
    grid_times_ms: np.ndarray,
    sample_rate: int = 44100,
    hop_length: int = 512,
) -> np.ndarray:
    """Linearly samples a (4, n_mels, T_frames) spectrogram at beat-grid timestamps.

    Returns:
        Array of shape (4, n_mels, N_steps) in the same float dtype (or float32).
    """
    if mel_4ch.ndim != 3:
        raise ValueError(f"Expected 3D tensor (C, n_mels, T), got shape {mel_4ch.shape}")

    _, _, num_frames = mel_4ch.shape
    if num_frames == 0 or len(grid_times_ms) == 0:
        return np.zeros((mel_4ch.shape[0], mel_4ch.shape[1], len(grid_times_ms)), dtype=mel_4ch.dtype)

    # Frame index for each grid timestamp
    frame_pos = (grid_times_ms.astype(np.float64) / 1000.0) * (sample_rate / hop_length)
    frame_pos = np.clip(frame_pos, 0.0, float(num_frames - 1))

    idx0 = np.floor(frame_pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, num_frames - 1)
    alpha = (frame_pos - idx0).astype(np.float32)[None, None, :]

    v0 = mel_4ch[:, :, idx0].astype(np.float32)
    v1 = mel_4ch[:, :, idx1].astype(np.float32)
    return (1.0 - alpha) * v0 + alpha * v1
