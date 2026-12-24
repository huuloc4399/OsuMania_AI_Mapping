"""BPM and first-beat offset estimation for inference on new audio."""

from __future__ import annotations

from pathlib import Path


def estimate_bpm_and_offset(
    audio_path: Path,
    manual_bpm: float | None = None,
    manual_offset_ms: float | None = None,
) -> tuple[float, float]:
    """Estimates (bpm, offset_ms), honoring explicit user overrides when provided."""
    if manual_bpm is not None and manual_offset_ms is not None:
        return float(manual_bpm), float(manual_offset_ms)

    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "librosa is required for automatic BPM/offset detection. "
            "Provide manual --bpm and --offset, or install extras: pip install -e '.[audio]'"
        ) from exc

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    est_bpm = float(np.atleast_1d(tempo)[0])

    if len(beat_frames) > 0:
        beat_times_sec = librosa.frames_to_time(beat_frames, sr=sr)
        est_offset_ms = float(beat_times_sec[0] * 1000.0)
    else:
        est_offset_ms = 0.0

    bpm = float(manual_bpm) if manual_bpm is not None else est_bpm
    offset = float(manual_offset_ms) if manual_offset_ms is not None else est_offset_ms
    return bpm, offset
