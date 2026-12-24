"""BPM and first-beat offset estimation (TimingAnlyz Windows CLI + librosa fallback)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

_BPM_RE = re.compile(r"BPM:\s*([0-9]+(?:\.[0-9]+)?)")
_OFFSET_RE = re.compile(r"Offset:\s*(-?[0-9]+(?:\.[0-9]+)?)")

DEFAULT_TIMING_ANLYZ_EXE = Path("timing/TimingAnlyz 0.32.4.exe")


def run_timing_anlyz(
    audio_path: Path,
    exe_path: Path = DEFAULT_TIMING_ANLYZ_EXE,
    manual_bpm: float | None = None,
    timeout_sec: int = 30,
) -> tuple[float, float] | None:
    """Runs Windows TimingAnlyz CLI if available (requires BASS.dll next to the .exe)."""
    if sys.platform != "win32" or not exe_path.exists():
        return None
    if not (exe_path.parent / "BASS.dll").exists():
        return None

    bpm_arg = f"{manual_bpm:.3f}" if manual_bpm is not None else "0"
    try:
        proc = subprocess.run(
            [str(exe_path), str(audio_path), bpm_arg],
            input="\n\n",
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None

    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    bpm_match = _BPM_RE.search(output)
    off_match = _OFFSET_RE.search(output)
    if not bpm_match or not off_match:
        return None
    return float(bpm_match.group(1)), float(off_match.group(1))


def estimate_bpm_and_offset(
    audio_path: Path,
    manual_bpm: float | None = None,
    manual_offset_ms: float | None = None,
    timing_exe: Path = DEFAULT_TIMING_ANLYZ_EXE,
    use_timing_anlyz: bool = True,
) -> tuple[float, float]:
    """Estimates (bpm, offset_ms), prioritizing manual overrides, then TimingAnlyz, then librosa."""
    if manual_bpm is not None and manual_offset_ms is not None:
        return float(manual_bpm), float(manual_offset_ms)

    if use_timing_anlyz:
        ta_res = run_timing_anlyz(
            audio_path=audio_path,
            exe_path=timing_exe,
            manual_bpm=manual_bpm,
        )
        if ta_res is not None:
            ta_bpm, ta_off = ta_res
            bpm = float(manual_bpm) if manual_bpm is not None else ta_bpm
            offset = float(manual_offset_ms) if manual_offset_ms is not None else ta_off
            return bpm, offset

    try:
        import librosa
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "librosa (or Windows TimingAnlyz + BASS.dll) is required for automatic BPM/offset detection. "
            "Provide manual --bpm and --offset-ms, or install extras: pip install -e '.[audio]'"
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
