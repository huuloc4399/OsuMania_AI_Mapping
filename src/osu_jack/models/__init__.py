"""Models, datasets, and evaluation metrics for osu!mania 4K Jack mapping."""

from .dataset import (
    MapSampleMeta,
    build_chunk_index,
    extract_chunk_arrays,
    load_manifest_records,
)
from .metrics import OnsetEvalReport, compute_onset_eval_report
from .pattern_dataset import (
    PatternSampleMeta,
    build_pattern_chunk_index,
    extract_note_events_from_grid,
    load_pattern_manifest_records,
    slice_pattern_chunk,
)

__all__ = [
    "MapSampleMeta",
    "OnsetEvalReport",
    "PatternSampleMeta",
    "build_chunk_index",
    "build_pattern_chunk_index",
    "compute_onset_eval_report",
    "extract_chunk_arrays",
    "extract_note_events_from_grid",
    "load_manifest_records",
    "load_pattern_manifest_records",
    "slice_pattern_chunk",
]
