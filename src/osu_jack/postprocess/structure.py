"""Musical structure analysis: Kiai/highlight energy detection and phrase repetition."""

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


def mirror_4bit_state(state: int) -> int:
    """Horizontally mirrors a 4K bitmask state (col 0<->3, col 1<->2)."""
    return int(_MIRROR_4BIT[int(state) & 15])


def compute_energy_envelope(
    spec_grid: np.ndarray,
    smooth_steps: int = 16,
) -> np.ndarray:
    """Computes a normalized [0, 1] musical energy envelope from 4-channel Log-Mel.

    Weights drums and bass higher so Kiai/highlight sections stand out clearly.
    """
    if spec_grid.ndim != 3 or spec_grid.shape[2] == 0:
        return np.zeros(0, dtype=np.float32)

    # Stem weights matching (drums, bass, vocals, other)
    weights = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float32)[: spec_grid.shape[0]]
    weights = weights / max(1e-6, float(weights.sum()))

    # Mean normalized Log-Mel energy per step -> weighted across stems
    per_stem = spec_grid.astype(np.float32).mean(axis=1)  # (4, N_steps)
    raw = (weights[:, None] * per_stem).sum(axis=0)  # (N_steps,)

    n_steps = len(raw)
    win = max(1, min(smooth_steps, n_steps))
    if win > 1:
        kernel = np.hanning(win + 2)[1:-1].astype(np.float32)
        kernel /= max(1e-6, float(kernel.sum()))
        smoothed = np.convolve(np.pad(raw, (win // 2, win - 1 - win // 2), mode="edge"), kernel, mode="valid")
        smoothed = smoothed[:n_steps]
    else:
        smoothed = raw

    lo = float(np.percentile(smoothed, 15))
    hi = float(np.percentile(smoothed, 90))
    if hi - lo < 1e-4:
        return np.full(n_steps, 0.5, dtype=np.float32)

    env = np.clip((smoothed - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return env


def detect_similar_phrases(
    spec_grid: np.ndarray,
    phrase_steps: int = 32,
    similarity_threshold: float = 0.90,
) -> dict[int, tuple[int, int]]:
    """Finds repeated musical measures/phrases using L2-normalized Mel signatures.

    Returns:
        Mapping target_phrase_idx -> (source_phrase_idx, occurrence_num),
        where occurrence_num >= 1 counts how many times that source motif has repeated.
    """
    n_steps = spec_grid.shape[2]
    n_phrases = n_steps // phrase_steps
    if n_phrases < 2:
        return {}

    sigs: list[np.ndarray] = []
    for p_idx in range(n_phrases):
        s0 = p_idx * phrase_steps
        seg = spec_grid[:, :, s0 : s0 + phrase_steps].astype(np.float32)
        # Split phrase into 4 beat quarters so rhythmic order inside the measure is preserved
        q_len = max(1, phrase_steps // 4)
        parts = [seg[:, :, q * q_len : (q + 1) * q_len].mean(axis=2).ravel() for q in range(4)]
        vec = np.concatenate(parts, axis=0)
        norm = float(np.linalg.norm(vec))
        sigs.append(vec / max(norm, 1e-6))

    sig_mat = np.stack(sigs, axis=0)  # (n_phrases, D)
    repeats: dict[int, tuple[int, int]] = {}
    occ_counts: dict[int, int] = {}

    for j in range(1, n_phrases):
        sims = sig_mat[:j] @ sig_mat[j]
        best_i = int(np.argmax(sims))
        if float(sims[best_i]) >= similarity_threshold:
            # Resolve root source so chained repeats map back consistently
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
) -> tuple[np.ndarray, int]:
    """Reuses and mirrors mapped patterns across repeated musical phrases.

    Odd repetitions (1st, 3rd...) horizontally mirror the motif (0<->3, 1<->2);
    even repetitions (2nd, 4th...) preserve the original orientation.
    """
    out = state_grid.copy()
    repeats = detect_similar_phrases(
        spec_grid=spec_grid,
        phrase_steps=phrase_steps,
        similarity_threshold=similarity_threshold,
    )
    if not repeats:
        return out, 0

    copied_phrases = 0
    for tgt_idx, (src_idx, occ_num) in repeats.items():
        s0 = src_idx * phrase_steps
        t0 = tgt_idx * phrase_steps
        src_slice = out[s0 : s0 + phrase_steps]
        # Skip copying if source phrase happened to be completely empty
        if int(np.sum(src_slice > 0)) == 0:
            continue

        if occ_num % 2 == 1:
            out[t0 : t0 + phrase_steps] = _MIRROR_4BIT[src_slice]
        else:
            out[t0 : t0 + phrase_steps] = src_slice
        copied_phrases += 1

    return out, copied_phrases
