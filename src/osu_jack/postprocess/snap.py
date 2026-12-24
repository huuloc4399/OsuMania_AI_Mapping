"""Grid snapping utilities for raw predicted onset timestamps."""

from __future__ import annotations

from collections.abc import Iterable


def snap_times_to_grid(
    times_ms: Iterable[float],
    bpm: float,
    offset_ms: float = 0.0,
    divisors: tuple[int, ...] = (4, 8, 12),
) -> list[int]:
    """Snaps each timestamp to the closest valid grid divisor (1/4, 1/8, 1/12 beat)."""
    if bpm <= 0:
        raise ValueError(f"BPM must be positive, got {bpm}")
    if not divisors:
        raise ValueError("divisors must not be empty")

    beat_length = 60000.0 / bpm
    snapped: list[int] = []
    seen: set[int] = set()

    for t in times_ms:
        rel = float(t) - offset_ms
        best_t = float(t)
        best_err = float("inf")
        for div in divisors:
            step = beat_length / div
            k = round(rel / step)
            cand = offset_ms + k * step
            err = abs(cand - float(t))
            if err < best_err:
                best_err = err
                best_t = cand
        t_int = max(0, round(best_t))
        if t_int not in seen:
            seen.add(t_int)
            snapped.append(t_int)

    snapped.sort()
    return snapped
