"""Rule-based post-processing for beat snapping and physical playability."""

from .playability import (
    PlayabilityConfig,
    PlayabilityReport,
    enforce_playability,
    refine_trills_and_stairs,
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
    "enforce_playability",
    "mirror_4bit_state",
    "refine_trills_and_stairs",
    "snap_times_to_grid",
]
