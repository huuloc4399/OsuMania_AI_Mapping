"""4-channel Log-Mel Spectrogram extraction and disk caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from osu_jack.osu_io.parser import parse_osu_file

from .grid import align_mel_to_grid, encode_beatmap_to_grid
from .separator import DemucsSeparator


@dataclass(slots=True)
class SpectrogramConfig:
    sample_rate: int = 44100
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 80
    f_min: float = 20.0
    f_max: float = 16000.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> SpectrogramConfig:
        s = cfg.get("spectrogram", {})
        return cls(
            sample_rate=int(s.get("sample_rate", cls.sample_rate)),
            n_fft=int(s.get("n_fft", cls.n_fft)),
            hop_length=int(s.get("hop_length", cls.hop_length)),
            n_mels=int(s.get("n_mels", cls.n_mels)),
            f_min=float(s.get("f_min", cls.f_min)),
            f_max=float(s.get("f_max", cls.f_max)),
        )


def compute_4ch_log_mel(
    stems_4ch: Any,
    stems_sr: int,
    spec_cfg: SpectrogramConfig,
) -> tuple[np.ndarray, float]:
    """Converts (4, channels, samples) stems into normalized Log-Mel (4, n_mels, T_frames)."""
    import torch
    import torchaudio

    if stems_sr != spec_cfg.sample_rate:
        stems_4ch = torchaudio.functional.resample(stems_4ch, stems_sr, spec_cfg.sample_rate)

    # Convert stereo stems to mono: (4, samples)
    mono_stems = stems_4ch.mean(dim=1)
    duration_ms = float(mono_stems.shape[-1]) * 1000.0 / float(spec_cfg.sample_rate)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=spec_cfg.sample_rate,
        n_fft=spec_cfg.n_fft,
        hop_length=spec_cfg.hop_length,
        n_mels=spec_cfg.n_mels,
        f_min=spec_cfg.f_min,
        f_max=spec_cfg.f_max,
        power=2.0,
    )
    mel = mel_transform(mono_stems)  # (4, n_mels, T_frames)
    log_mel = torch.log(mel.clamp_min(1e-5))

    # Standardize per stem channel so drums/bass/vocals/other have balanced dynamic range
    mean = log_mel.mean(dim=(1, 2), keepdim=True)
    std = log_mel.std(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    norm_mel = ((log_mel - mean) / std).numpy().astype(np.float32)
    return norm_mel, duration_ms


def extract_and_cache_map(
    record: dict[str, Any],
    dataset_root: Path,
    audio_mel_dir: Path,
    map_cache_dir: Path,
    separator: DemucsSeparator,
    spec_cfg: SpectrogramConfig,
    subdivision: int = 8,
    snap_tolerance_ratio: float = 0.5,
    dtype: str = "float16",
    save_audio_mel: bool = True,
) -> Path:
    """Extracts (or loads cached) 4-ch Mel for audio_hash and saves beat-grid .npz for a map."""
    osu_hash = record["osu_hash"]
    out_npz = map_cache_dir / f"{osu_hash}.npz"
    if out_npz.exists():
        return out_npz

    audio_hash = record["audio_hash"]
    mel_cache_path = audio_mel_dir / f"{audio_hash}.npz"

    if mel_cache_path.exists():
        cached = np.load(mel_cache_path)
        mel_4ch = cached["mel_4ch"]
        duration_ms = float(cached["duration_ms"])
    else:
        audio_path = dataset_root / record["audio_relpath"]
        stems, stems_sr = separator.separate_file(audio_path)
        mel_4ch, duration_ms = compute_4ch_log_mel(stems, stems_sr, spec_cfg)
        if save_audio_mel:
            audio_mel_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                mel_cache_path,
                mel_4ch=mel_4ch.astype(np.float16 if dtype == "float16" else np.float32),
                duration_ms=np.float32(duration_ms),
            )

    osu_path = dataset_root / record["osu_relpath"]
    beatmap = parse_osu_file(osu_path)
    grid = encode_beatmap_to_grid(
        beatmap=beatmap,
        duration_ms=duration_ms,
        subdivision=subdivision,
        snap_tolerance_ratio=snap_tolerance_ratio,
    )
    spec_grid = align_mel_to_grid(
        mel_4ch=mel_4ch,
        grid_times_ms=grid.grid_times_ms,
        sample_rate=spec_cfg.sample_rate,
        hop_length=spec_cfg.hop_length,
    )

    np_dtype = np.float16 if dtype == "float16" else np.float32
    map_cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        spec_grid=spec_grid.astype(np_dtype),
        grid_times_ms=grid.grid_times_ms,
        step_dt_ms=grid.step_dt_ms,
        labels_4bit=grid.labels_4bit,
        density=grid.density,
        star_rating=np.float32(record.get("star_rating") or 0.0),
        bpm=np.float32(record["metrics"]["primary_bpm"]),
    )
    return out_npz
