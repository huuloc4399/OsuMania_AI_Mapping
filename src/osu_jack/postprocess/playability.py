"""Physical playability constraints for 4K Jack beatmaps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_POPCOUNT = [i.bit_count() for i in range(16)]
_TWO_HAND_JUMPS = (0b0011, 0b1100)  # Left hand (cols 1&2) vs Right hand (cols 3&4)
_SPLIT_JUMPS = frozenset({0b0101, 0b1010, 0b1001, 0b0110})  # Split-finger jumps (1&3, 2&4, etc.)


@dataclass(slots=True)
class PlayabilityConfig:
    """Physical hand & speed constraints applied after Model 2 decoding."""

    min_same_col_ms: float = 75.0
    max_hand_imbalance: float = 0.68
    max_anchor_len: int = 6
    refine_trills: bool = True
    trill_max_dt_ms: float = 145.0

    @classmethod
    def from_dict(cls, cfg: dict) -> PlayabilityConfig:
        p = cfg.get("postprocess", {})
        return cls(
            min_same_col_ms=float(p.get("min_same_col_ms", cls.min_same_col_ms)),
            max_hand_imbalance=float(p.get("max_hand_imbalance", cls.max_hand_imbalance)),
            max_anchor_len=int(p.get("max_anchor_len", cls.max_anchor_len)),
            refine_trills=bool(p.get("refine_trills", cls.refine_trills)),
            trill_max_dt_ms=float(p.get("trill_max_dt_ms", cls.trill_max_dt_ms)),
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


def _state_to_cols(state: int) -> list[int]:
    return [c for c in range(4) if (state >> c) & 1]


def _run_respects_min_interval(
    rows: list[tuple[int, int]],
    start: int,
    end: int,
    new_states: list[int],
    min_same_col_ms: float,
) -> bool:
    """Ensures replacing rows[start..end] never breaks min_same_col_ms with neighbors."""
    for offset, cand_s in enumerate(new_states):
        idx = start + offset
        t_cur = float(rows[idx][0])

        j = idx - 1
        while j >= 0 and (t_cur - float(rows[j][0])) < min_same_col_ms:
            other_s = new_states[j - start] if j >= start else rows[j][1]
            if cand_s & other_s:
                return False
            j -= 1

        k = end + 1
        while k < len(rows) and (float(rows[k][0]) - t_cur) < min_same_col_ms:
            if cand_s & rows[k][1]:
                return False
            k += 1
    return True


def _is_smooth_4k_stair(cols: list[int]) -> bool:
    """Returns True if a single-note run is already a continuous 4K staircase."""
    if len(cols) < 4 or len(set(cols[:4])) < 3:
        return False
    mono_wrap = all(((cols[i] - cols[i - 1]) % 4) in (1, 3) for i in range(1, len(cols)))
    adj_zigzag = all(abs(cols[i] - cols[i - 1]) == 1 for i in range(1, len(cols)))
    return mono_wrap or adj_zigzag


def _build_stair_candidates(length: int, start_col: int, prefer_desc: bool) -> list[list[int]]:
    """Builds smooth 4K staircase state sequences (1->2->3->4 / 4->3->2->1 / zigzag)."""
    phases = [start_col, (start_col + 1) % 4, (start_col + 2) % 4, (start_col + 3) % 4]
    seq_lists: list[list[int]] = []

    asc_first = [[(p + i) % 4 for i in range(length)] for p in phases]
    desc_first = [[(p - i) % 4 for i in range(length)] for p in phases]
    if prefer_desc:
        seq_lists.extend(desc_first)
        seq_lists.extend(asc_first)
    else:
        seq_lists.extend(asc_first)
        seq_lists.extend(desc_first)

    if length >= 6:
        wave = [0, 1, 2, 3, 2, 1]
        seq_lists.append([wave[i % len(wave)] for i in range(length)])
        seq_lists.append([3 - wave[i % len(wave)] for i in range(length)])

    return [[1 << c for c in seq] for seq in seq_lists]


def _is_awkward_single_trill(cols: list[int]) -> bool:
    """Returns True only for genuine 2-col or cross-hand split single trills (not stairs/jacks)."""
    if len(cols) < 4 or _is_smooth_4k_stair(cols):
        return False
    if len(set(cols)) == 2:
        return True
    return all((cols[i] < 2) != (cols[i - 1] < 2) for i in range(1, len(cols)))


def _match_strict_split_jump_trill(rows: list[tuple[int, int]], start: int, trill_max_dt_ms: float) -> int:
    """Finds end index of a strict >=4-row oscillating split-jump trill (A<->B), else -1."""
    n = len(rows)
    if start + 3 >= n:
        return -1
    s0 = rows[start][1]
    s1 = rows[start + 1][1]
    if s0 not in _SPLIT_JUMPS or s1 not in _SPLIT_JUMPS or s0 == s1 or (s0 & s1) != 0:
        return -1
    if float(rows[start + 1][0]) - float(rows[start][0]) > trill_max_dt_ms:
        return -1

    end = start + 1
    while end + 1 < n:
        t_next, s_next = rows[end + 1]
        if float(t_next) - float(rows[end][0]) > trill_max_dt_ms:
            break
        expected = s0 if ((end + 1 - start) % 2 == 0) else s1
        if s_next != expected:
            break
        end += 1
    return end if (end - start + 1) >= 4 else -1


def refine_trills_and_stairs(
    rows: list[tuple[int, int]],
    min_same_col_ms: float = 75.0,
    trill_max_dt_ms: float = 145.0,
) -> list[tuple[int, int]]:
    """Surgically rewrites genuine fast trill runs without altering Jacks or regular chords.

    - Strict >=4-row oscillating split-jump trills (1&3<->2&4, 1&4<->2&3) become two-hand
      jump trills (1&2<->3&4).
    - Strict >=4-row non-jack single trills (1-3-1-3, 1-3-2-4, 1-2-1-2) become 4K stairs.
    - All Jacks, chordjacks, 2-3 hit chord transitions, and sections > trill_max_dt_ms are
      left untouched.
    """
    n = len(rows)
    if n < 4:
        return list(rows)

    out = list(rows)
    idx = 0
    stair_toggle = 0

    while idx < n:
        _, s0 = out[idx]
        d = _POPCOUNT[s0]

        if d == 2:
            trill_end = _match_strict_split_jump_trill(out, idx, trill_max_dt_ms)
            if trill_end >= 0:
                run_len = trill_end - idx + 1
                prev_s = out[idx - 1][1] if idx > 0 else 0
                pref_first = 1 if (prev_s & _TWO_HAND_JUMPS[0]) != 0 else 0
                for first_idx in (pref_first, 1 - pref_first):
                    cand = [_TWO_HAND_JUMPS[(first_idx + k) % 2] for k in range(run_len)]
                    if _run_respects_min_interval(out, idx, trill_end, cand, min_same_col_ms):
                        for off, new_s in enumerate(cand):
                            out[idx + off] = (out[idx + off][0], new_s)
                        break
                idx = trill_end + 1
                continue
            idx += 1
            continue

        if d == 1:
            end = idx
            while end + 1 < n:
                t_next, s_next = out[end + 1]
                dt = float(t_next) - float(out[end][0])
                if _POPCOUNT[s_next] != 1 or dt > trill_max_dt_ms or (s_next & out[end][1]) != 0:
                    break
                end += 1

            run_len = end - idx + 1
            if run_len >= 4:
                cols = [_state_to_cols(out[k][1])[0] for k in range(idx, end + 1)]
                if _is_awkward_single_trill(cols):
                    prefer_desc = (stair_toggle % 2) == 1
                    for cand in _build_stair_candidates(run_len, cols[0], prefer_desc=prefer_desc):
                        if _run_respects_min_interval(out, idx, end, cand, min_same_col_ms):
                            for off, new_s in enumerate(cand):
                                out[idx + off] = (out[idx + off][0], new_s)
                            stair_toggle += 1
                            break
            idx = end + 1
            continue

        idx += 1

    return out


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

    raw_nonempty: list[tuple[int, int]] = []
    chosen_rows: list[tuple[int, int]] = []
    dropped_notes = 0

    for row_idx, (t_ms, raw_state) in enumerate(events):
        raw_state = int(raw_state) & 15
        desired_density = _POPCOUNT[raw_state]
        if desired_density == 0:
            continue
        raw_nonempty.append((int(t_ms), raw_state))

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

        chosen_rows.append((int(t_ms), best_state))

        for col in range(4):
            if (best_state >> col) & 1:
                dt = float(t_ms) - last_col_time[col]
                if dt <= max(240.0, cfg.min_same_col_ms * 3.0):
                    anchor_streak[col] += 1
                else:
                    anchor_streak[col] = 1
                last_col_time[col] = float(t_ms)
                if col < 2:
                    left_count += 1
                else:
                    right_count += 1
            else:
                anchor_streak[col] = 0

    if cfg.refine_trills:
        chosen_rows = refine_trills_and_stairs(
            chosen_rows,
            min_same_col_ms=cfg.min_same_col_ms,
            trill_max_dt_ms=cfg.trill_max_dt_ms,
        )

    # Recompute final physical stats & notes from finalized rows
    last_col_time = [-1e9, -1e9, -1e9, -1e9]
    anchor_streak = [0, 0, 0, 0]
    left_count = 0
    right_count = 0
    min_interval_seen = float("inf")
    max_anchor_seen = 0
    notes_out: list[tuple[int, int]] = []

    for t_ms, final_state in chosen_rows:
        for col in range(4):
            if (final_state >> col) & 1:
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

    # Compare final rows against non-empty inputs to count adjusted rows accurately
    chosen_by_t = {t: s for t, s in chosen_rows}
    adjusted_rows = sum(1 for t, raw_s in raw_nonempty if chosen_by_t.get(t) != raw_s)
    dropped_notes = sum(
        max(0, _POPCOUNT[raw_s] - _POPCOUNT[chosen_by_t.get(t, 0)]) for t, raw_s in raw_nonempty
    )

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
