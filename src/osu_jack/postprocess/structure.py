"""Musical structure analysis: sustained Kiai detection and varied phrase repetition."""

from __future__ import annotations

import numpy as np

# Horizontal 4K mirror lookup: col 0 <-> 3, col 1 <-> 2
_MIRROR_4BIT = np.array(
    [
        ((s & 1) << 3) | ((s & 2) << 1) | ((s & 4) >> 1) | ((s & 8) >> 3)
        for s in range(16)
    ],
    dtype=np.int64,
)


def _build_perm_lut(col_map: tuple[int, int, int, int]) -> np.ndarray:
    """Builds a 16-entry lookup table mapping bitmask columns via col_map[old_col] = new_col."""
    lut = np.zeros(16, dtype=np.int64)
    for s in range(16):
        out_s = 0
        for old_c in range(4):
            if (s >> old_c) & 1:
                out_s |= 1 << col_map[old_c]
        lut[s] = out_s
    return lut


# Musical 4K column permutations preserving jack/chord ergonomics:
# mirror, left-hand flip, right-hand flip, cyclic shift +1, cyclic shift -1, identity
_VARIATION_LUTS: list[np.ndarray] = [
    _build_perm_lut((3, 2, 1, 0)),  # Full mirror
    _build_perm_lut((1, 0, 2, 3)),  # Left-hand swap
    _build_perm_lut((0, 1, 3, 2)),  # Right-hand swap
    _build_perm_lut((1, 2, 3, 0)),  # Cyclic shift right
    _build_perm_lut((3, 0, 1, 2)),  # Cyclic shift left
    _build_perm_lut((0, 1, 2, 3)),  # Identity
]


def mirror_4bit_state(state: int) -> int:
    """Horizontally mirrors a 4K bitmask state (col 0<->3, col 1<->2)."""
    return int(_MIRROR_4BIT[int(state) & 15])


def compute_energy_envelope(
    spec_grid: np.ndarray,
    smooth_steps: int = 64,
    stem_weights: tuple[float, float, float, float] = (0.30, 0.20, 0.25, 0.25),
) -> np.ndarray:
    """Computes a normalized [0, 1] macro-energy envelope across all 4 stems.

    Balances drums/bass with vocals/other and smooths over ~8 beats (64 steps)
    so highlight/chorus sections stay sustained instead of flickering.
    """
    if spec_grid.ndim != 3 or spec_grid.shape[2] == 0:
        return np.zeros(0, dtype=np.float32)

    weights = np.array(stem_weights[: spec_grid.shape[0]], dtype=np.float32)
    weights = weights / max(1e-6, float(weights.sum()))

    per_stem = spec_grid.astype(np.float32).mean(axis=1)  # (4, N_steps)
    raw = (weights[:, None] * per_stem).sum(axis=0)

    n_steps = len(raw)
    win = max(1, min(smooth_steps, n_steps))
    if win > 1:
        kernel = np.hanning(win + 2)[1:-1].astype(np.float32)
        kernel /= max(1e-6, float(kernel.sum()))
        padded = np.pad(raw, (win // 2, win - 1 - win // 2), mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")[:n_steps]
    else:
        smoothed = raw

    lo = float(np.percentile(smoothed, 15))
    hi = float(np.percentile(smoothed, 90))
    if hi - lo < 1e-4:
        return np.full(n_steps, 0.5, dtype=np.float32)

    return np.clip((smoothed - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def detect_kiai_sections(
    energy_env: np.ndarray,
    enter_thresh: float = 0.62,
    exit_thresh: float = 0.48,
    min_kiai_steps: int = 64,
    min_gap_steps: int = 48,
) -> np.ndarray:
    """Detects long, continuous Kiai highlight sections via hysteresis and gap-merging."""
    n = len(energy_env)
    if n == 0:
        return np.zeros(0, dtype=bool)

    # 1. Hysteresis thresholding avoids rapid ON/OFF chatter near a single threshold
    kiai = np.zeros(n, dtype=bool)
    active = False
    for i in range(n):
        e = float(energy_env[i])
        if not active and e >= enter_thresh:
            active = True
        elif active and e < exit_thresh:
            active = False
        kiai[i] = active

    eff_min = min(min_kiai_steps, max(1, n // 3))
    min_blip = max(1, eff_min // 2)

    def _drop_short_runs(arr: np.ndarray, min_len: int) -> None:
        idx = 0
        while idx < n:
            if arr[idx]:
                end = idx
                while end < n and arr[end]:
                    end += 1
                if (end - idx) < min_len:
                    arr[idx:end] = False
                idx = end
            else:
                idx += 1

    # 2. Drop tiny noise spikes before bridging gaps so random spikes don't merge into chorus
    _drop_short_runs(kiai, min_blip)

    # 3. Bridge short non-kiai dips (< min_gap_steps) inside a chorus
    if min_gap_steps > 0:
        i = 0
        while i < n:
            if not kiai[i]:
                j = i
                while j < n and not kiai[j]:
                    j += 1
                has_left = i > 0 and kiai[i - 1]
                has_right = j < n and kiai[j]
                if has_left and has_right and (j - i) < min_gap_steps:
                    kiai[i:j] = True
                i = j
            else:
                i += 1

    # 4. Enforce final minimum sustained Kiai duration
    _drop_short_runs(kiai, eff_min)
    return kiai


def detect_similar_phrases(
    spec_grid: np.ndarray,
    phrase_steps: int = 32,
    similarity_threshold: float = 0.90,
) -> dict[int, tuple[int, int]]:
    """Finds repeated musical measures/phrases using L2-normalized Mel signatures."""
    n_steps = spec_grid.shape[2]
    n_phrases = n_steps // phrase_steps
    if n_phrases < 2:
        return {}

    sigs: list[np.ndarray] = []
    for p_idx in range(n_phrases):
        s0 = p_idx * phrase_steps
        seg = spec_grid[:, :, s0 : s0 + phrase_steps].astype(np.float32)
        q_len = max(1, phrase_steps // 4)
        parts = [seg[:, :, q * q_len : (q + 1) * q_len].mean(axis=2).ravel() for q in range(4)]
        vec = np.concatenate(parts, axis=0)
        norm = float(np.linalg.norm(vec))
        sigs.append(vec / max(norm, 1e-6))

    sig_mat = np.stack(sigs, axis=0)
    repeats: dict[int, tuple[int, int]] = {}
    occ_counts: dict[int, int] = {}

    for j in range(1, n_phrases):
        sims = sig_mat[:j] @ sig_mat[j]
        best_i = int(np.argmax(sims))
        if float(sims[best_i]) >= similarity_threshold:
            root = repeats[best_i][0] if best_i in repeats else best_i
            occ = occ_counts.get(root, 0) + 1
            occ_counts[root] = occ
            repeats[j] = (root, occ)

    return repeats


def apply_phrase_consistency(
    state_grid: np.ndarray,
    spec_grid: np.ndarray,
    phrase_steps: int = 32,
    similarity_threshold: float = 0.90,
    preserve_prob: float = 0.85,
    tail_keep_steps: int = 8,
    seed: int | None = None,
) -> tuple[np.ndarray, int]:
    """Reuses repeated motifs with varied column permutations and organic tail fills.

    Instead of rigid 100% mirroring every time, samples a musical 4K column permutation
    (mirror, hand-swap, cyclic shift), keeps the tail end (`tail_keep_steps`) from Model 2
    for fresh fills, and allows slight per-row variation (`1 - preserve_prob`).
    """
    out = state_grid.copy()
    repeats = detect_similar_phrases(
        spec_grid=spec_grid,
        phrase_steps=phrase_steps,
        similarity_threshold=similarity_threshold,
    )
    if not repeats:
        return out, 0

    rng = np.random.default_rng(seed)
    copied_phrases = 0
    core_len = max(1, phrase_steps - max(0, tail_keep_steps))

    for tgt_idx, (src_idx, occ_num) in repeats.items():
        s0 = src_idx * phrase_steps
        t0 = tgt_idx * phrase_steps
        src_slice = out[s0 : s0 + core_len]
        if int(np.sum(src_slice > 0)) == 0:
            continue

        # On first repeat prefer mirror/hand-swap; on later repeats allow broader permutations
        if occ_num == 1:
            lut_idx = int(rng.choice([0, 1, 2], p=[0.6, 0.2, 0.2]))
        else:
            lut_idx = int(rng.integers(0, len(_VARIATION_LUTS)))
        lut = _VARIATION_LUTS[lut_idx]
        transformed = lut[src_slice]

        tgt_slice = out[t0 : t0 + core_len]
        if preserve_prob >= 1.0:
            out[t0 : t0 + core_len] = transformed
        else:
            # Blend: keep motif on most rows, keep Model 2's fresh prediction on ~15% rows
            keep_mask = rng.random(core_len) < preserve_prob
            # Never erase a note into empty if Model 2 had a note there; only vary active notes
            blended = np.where(keep_mask | (tgt_slice == 0), transformed, tgt_slice)
            out[t0 : t0 + core_len] = blended

        copied_phrases += 1

    return out, copied_phrases
