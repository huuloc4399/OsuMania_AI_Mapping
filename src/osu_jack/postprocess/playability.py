"""Physical playability constraints for 4K Jack beatmaps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_POPCOUNT = [i.bit_count() for i in range(16)]


@dataclass(slots=True)
class PlayabilityConfig:
    """Physical hand & speed constraints applied after Model 2 decoding."""

    min_same_col_ms: float = 75.0
    max_hand_imbalance: float = 0.68
    max_anchor_len: int = 6

    @classmethod
    def from_dict(cls, cfg: dict) -> PlayabilityConfig:
        p = cfg.get("postprocess", {})
        return cls(
            min_same_col_ms=float(p.get("min_same_col_ms", cls.min_same_col_ms)),
            max_hand_imbalance=float(p.get("max_hand_imbalance", cls.max_hand_imbalance)),
            max_anchor_len=int(p.get("max_anchor_len", cls.max_anchor_len)),
        )


@dataclass(slots=True)
class PlayabilityReport:
    """Cleaned note events and diagnostic statistics."""

    total_rows: int
    adjusted_rows: int
    dropped_notes: int
    final_left_ratio: float
    min_col_interval_ms: float
    max_anchor_seen: int
    notes: list[tuple[int, int]]


def effective_min_col_interval_ms(star_rating: float, base_floor_ms: float = 75.0) -> float:
    """Scales minimum same-column jack interval by target Star Rating (softer at 6*, faster at 8*)."""
    sr_scaled = float(np.interp(star_rating, [5.8, 7.8], [96.0, base_floor_ms]))
    return max(base_floor_ms, sr_scaled)


def _state_to_cols(state: int) -> list[int]:
    return [c for c in range(4) if (state >> c) & 1]


def enforce_playability(
    events: list[tuple[int, int]],
    state_probs: np.ndarray | None = None,
    cfg: PlayabilityConfig | None = None,
) -> PlayabilityReport:
    """Enforces min same-column interval, anchor cap, and left/right hand balance.

    Args:
        events: List of (time_ms, state_4bit) sorted chronologically.
        state_probs: Optional (N, 16) probability array from Model 2.
        cfg: PlayabilityConfig constraints.
    """
    if cfg is None:
        cfg = PlayabilityConfig()

    last_col_time = [-1e9, -1e9, -1e9, -1e9]
    anchor_streak = [0, 0, 0, 0]
    left_count = 0
    right_count = 0

    adjusted_rows = 0
    dropped_notes = 0
    min_interval_seen = float("inf")
    max_anchor_seen = 0
    notes_out: list[tuple[int, int]] = []

    for row_idx, (t_ms, raw_state) in enumerate(events):
        raw_state = int(raw_state) & 15
        desired_density = _POPCOUNT[raw_state]
        if desired_density == 0:
            continue

        # Determine physically available columns at t_ms
        avail_mask = 0
        for col in range(4):
            dt = float(t_ms) - last_col_time[col]
            if dt >= cfg.min_same_col_ms and anchor_streak[col] < cfg.max_anchor_len:
                avail_mask |= 1 << col

        # Collect valid candidate states using only available columns
        exact_cands = [
            s for s in range(1, 16)
            if (s & ~avail_mask) == 0 and _POPCOUNT[s] == desired_density
        ]
        if exact_cands:
            cands = exact_cands
        else:
            # Reduce chord density only if physical speed limits require it
            cands = [
                s for s in range(1, 16)
                if (s & ~avail_mask) == 0 and _POPCOUNT[s] < desired_density
            ]
            if not cands:
                dropped_notes += desired_density
                adjusted_rows += 1
                continue
            max_d = max(_POPCOUNT[s] for s in cands)
            cands = [s for s in cands if _POPCOUNT[s] == max_d]

        # Score candidates: preserve model preference while respecting hand balance
        total_so_far = left_count + right_count
        best_state = cands[0]
        best_score = -1e18

        for s in cands:
            if state_probs is not None and row_idx < len(state_probs):
                base_score = float(np.log(max(float(state_probs[row_idx, s]), 1e-6)))
            else:
                overlap = _POPCOUNT[s & raw_state]
                diff = _POPCOUNT[s ^ raw_state]
                base_score = 2.0 * overlap - 0.5 * diff

            # Hand balance penalty after enough notes accumulate
            add_left = _POPCOUNT[s & 0b0011]
            add_right = _POPCOUNT[s & 0b1100]
            new_total = total_so_far + add_left + add_right
            balance_penalty = 0.0
            if new_total >= 24:
                new_left_ratio = (left_count + add_left) / new_total
                imbalance = max(new_left_ratio, 1.0 - new_left_ratio)
                if imbalance > cfg.max_hand_imbalance:
                    balance_penalty = 8.0 * (imbalance - cfg.max_hand_imbalance)

            score = base_score - balance_penalty
            if score > best_score:
                best_score = score
                best_state = s

        if best_state != raw_state:
            adjusted_rows += 1
            dropped_notes += max(0, desired_density - _POPCOUNT[best_state])

        # Commit chosen columns and update tracking state
        for col in range(4):
            if (best_state >> col) & 1:
                dt = float(t_ms) - last_col_time[col]
                if last_col_time[col] > -1e8:
                    min_interval_seen = min(min_interval_seen, dt)
                if dt <= max(240.0, cfg.min_same_col_ms * 3.0):
                    anchor_streak[col] += 1
                else:
                    anchor_streak[col] = 1
                max_anchor_seen = max(max_anchor_seen, anchor_streak[col])
                last_col_time[col] = float(t_ms)

                if col < 2:
                    left_count += 1
                else:
                    right_count += 1
                notes_out.append((int(t_ms), col))
            else:
                anchor_streak[col] = 0

    total_notes = left_count + right_count
    final_left_ratio = (left_count / total_notes) if total_notes > 0 else 0.5
    if min_interval_seen == float("inf"):
        min_interval_seen = 0.0

    return PlayabilityReport(
        total_rows=len(events),
        adjusted_rows=adjusted_rows,
        dropped_notes=dropped_notes,
        final_left_ratio=final_left_ratio,
        min_col_interval_ms=min_interval_seen,
        max_anchor_seen=max_anchor_seen,
        notes=notes_out,
    )
