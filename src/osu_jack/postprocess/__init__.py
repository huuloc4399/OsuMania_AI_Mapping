"""Rule-based post-processing for beat snapping and physical playability."""

from .playability import (
    PlayabilityConfig,
    PlayabilityReport,
    effective_min_col_interval_ms,
    enforce_playability,
)
from .snap import snap_times_to_grid
from .structure import (
    apply_phrase_consistency,
    compute_energy_envelope,
    detect_kiai_sections,
    detect_similar_phrases,
    mirror_4bit_state,
)

__all__ = [
    "PlayabilityConfig",
    "PlayabilityReport",
    "apply_phrase_consistency",
    "compute_energy_envelope",
    "detect_kiai_sections",
    "detect_similar_phrases",
    "effective_min_col_interval_ms",
    "enforce_playability",
    "mirror_4bit_state",
    "snap_times_to_grid",
]
