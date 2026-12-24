"""Dataset loading and chunk indexing for cached beat-aligned .npz features."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class MapSampleMeta:
    """Metadata linking a manifest entry to its cached .npz feature file."""

    osu_hash: str
    split: str
    npz_path: Path
    title: str
    artist: str
    difficulty_name: str
    star_rating: float
    bpm: float
    n_steps: int


def load_manifest_records(
    manifest_path: Path,
    maps_cache_dir: Path,
    split: str | None = None,
) -> list[MapSampleMeta]:
    """Loads manifest entries whose cached .npz file exists on disk."""
    items: list[MapSampleMeta] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec_split = rec.get("split", "train")
            if split is not None and rec_split != split:
                continue

            osu_hash = rec["osu_hash"]
            npz_path = maps_cache_dir / f"{osu_hash}.npz"
            if not npz_path.exists():
                continue

            with np.load(npz_path) as data:
                n_steps = int(data["density"].shape[0])
            if n_steps <= 0:
                continue

            items.append(
                MapSampleMeta(
                    osu_hash=osu_hash,
                    split=rec_split,
                    npz_path=npz_path,
                    title=rec.get("title", ""),
                    artist=rec.get("artist", ""),
                    difficulty_name=rec.get("difficulty_name", ""),
                    star_rating=float(rec.get("star_rating") or 5.0),
                    bpm=float(rec.get("metrics", {}).get("primary_bpm") or 150.0),
                    n_steps=n_steps,
                )
            )
    return items


def build_chunk_index(
    items: list[MapSampleMeta],
    seq_len: int = 256,
    stride: int = 128,
) -> list[tuple[int, int]]:
    """Builds sliding-window (map_idx, start_step) chunks across all maps."""
    if seq_len <= 0 or stride <= 0:
        raise ValueError("seq_len and stride must be positive")

    chunks: list[tuple[int, int]] = []
    for map_idx, item in enumerate(items):
        if item.n_steps <= seq_len:
            chunks.append((map_idx, 0))
            continue

        start = 0
        while start < item.n_steps:
            chunks.append((map_idx, start))
            if start + seq_len >= item.n_steps:
                break
            start += stride
    return chunks


def augment_spec_numpy(
    spec: np.ndarray,
    valid_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Applies SpecAugment (freq/time masking), stem gain jitter, and mild noise."""
    if valid_len <= 0:
        return spec

    out = spec.copy()
    n_ch, n_mels, _ = out.shape

    # Mild per-stem gain jitter (0.85..1.15)
    gains = rng.uniform(0.85, 1.15, size=(n_ch, 1, 1)).astype(np.float32)
    out[:, :, :valid_len] *= gains

    # Stem channel dropout (15% chance) so the model does not over-rely on bass alone
    if n_ch >= 4 and float(rng.random()) < 0.15:
        drop_ch = int(rng.integers(0, n_ch))
        out[drop_ch, :, :valid_len] *= 0.15

    # Frequency masking (1-2 bands)
    for _ in range(int(rng.integers(1, 3))):
        f_w = int(rng.integers(4, 13))
        if n_mels > f_w:
            f0 = int(rng.integers(0, n_mels - f_w))
            out[:, f0 : f0 + f_w, :valid_len] = 0.0

    # Time masking (1-2 short spans)
    if valid_len > 16:
        for _ in range(int(rng.integers(1, 3))):
            t_w = int(rng.integers(3, min(17, valid_len // 4 + 4)))
            t0 = int(rng.integers(0, valid_len - t_w))
            out[:, :, t0 : t0 + t_w] = 0.0

    # Mild Gaussian noise
    noise = rng.normal(0.0, 0.04, size=(n_ch, n_mels, valid_len)).astype(np.float32)
    out[:, :, :valid_len] += noise
    return out


def extract_chunk_arrays(
    spec_grid: np.ndarray,
    step_dt_ms: np.ndarray,
    density: np.ndarray,
    labels_4bit: np.ndarray,
    star_rating: float,
    bpm: float,
    start: int,
    seq_len: int,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Slices and right-pads a single chunk of length `seq_len`."""
    total_steps = int(density.shape[0])
    end = min(start + seq_len, total_steps)
    valid_len = max(0, end - start)

    n_ch, n_mels, _ = spec_grid.shape
    spec_out = np.zeros((n_ch, n_mels, seq_len), dtype=np.float32)
    cond_out = np.zeros((seq_len, 3), dtype=np.float32)
    density_out = np.zeros((seq_len,), dtype=np.int64)
    labels_out = np.zeros((seq_len,), dtype=np.int64)
    mask_out = np.zeros((seq_len,), dtype=bool)

    if valid_len > 0:
        spec_out[:, :, :valid_len] = spec_grid[:, :, start:end].astype(np.float32)
        if augment:
            spec_out = augment_spec_numpy(
                spec_out, valid_len, rng if rng is not None else np.random.default_rng()
            )
        cond_out[:valid_len, 0] = star_rating / 10.0
        cond_out[:valid_len, 1] = bpm / 200.0
        cond_out[:valid_len, 2] = step_dt_ms[start:end].astype(np.float32) / 150.0
        density_out[:valid_len] = density[start:end].astype(np.int64)
        labels_out[:valid_len] = labels_4bit[start:end].astype(np.int64)
        mask_out[:valid_len] = True

    return {
        "spec": spec_out,
        "cond": cond_out,
        "density": density_out,
        "labels_4bit": labels_out,
        "valid_mask": mask_out,
    }


def make_torch_onset_dataset(
    items: list[MapSampleMeta],
    seq_len: int = 256,
    stride: int = 128,
    preload: bool = True,
    augment: bool = False,
    jitter_steps: int = 32,
) -> Any:
    """Constructs a PyTorch Dataset yielding padded chunks for Model 1 training."""
    import torch
    from torch.utils.data import Dataset

    chunks = build_chunk_index(items, seq_len=seq_len, stride=stride)

    class _OnsetSequenceDataset(Dataset):
        def __init__(self) -> None:
            self.items = items
            self.chunks = chunks
            self.seq_len = seq_len
            self.augment = augment
            self.jitter_steps = jitter_steps
            self.rng = np.random.default_rng()
            self._cache: list[dict[str, np.ndarray]] | None = None
            if preload:
                self._cache = [self._load_npz(it.npz_path) for it in items]

        @staticmethod
        def _load_npz(path: Path) -> dict[str, np.ndarray]:
            with np.load(path) as data:
                return {
                    "spec_grid": data["spec_grid"],
                    "step_dt_ms": data["step_dt_ms"],
                    "density": data["density"],
                    "labels_4bit": data["labels_4bit"],
                }

        def __len__(self) -> int:
            return len(self.chunks)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            map_idx, start = self.chunks[idx]
            meta = self.items[map_idx]
            arrs = (
                self._cache[map_idx]
                if self._cache is not None
                else self._load_npz(meta.npz_path)
            )
            if self.augment and self.jitter_steps > 0 and meta.n_steps > self.seq_len:
                shift = int(self.rng.integers(-self.jitter_steps, self.jitter_steps + 1))
                start = max(0, min(start + shift, meta.n_steps - self.seq_len))

            chunk = extract_chunk_arrays(
                spec_grid=arrs["spec_grid"],
                step_dt_ms=arrs["step_dt_ms"],
                density=arrs["density"],
                labels_4bit=arrs["labels_4bit"],
                star_rating=meta.star_rating,
                bpm=meta.bpm,
                start=start,
                seq_len=self.seq_len,
                augment=self.augment,
                rng=self.rng,
            )
            return {
                "spec": torch.from_numpy(chunk["spec"]),
                "cond": torch.from_numpy(chunk["cond"]),
                "density": torch.from_numpy(chunk["density"]),
                "labels_4bit": torch.from_numpy(chunk["labels_4bit"]),
                "valid_mask": torch.from_numpy(chunk["valid_mask"]),
            }

        def compute_class_counts(self) -> np.ndarray:
            counts = np.zeros(5, dtype=np.int64)
            for map_idx, meta in enumerate(self.items):
                arrs = (
                    self._cache[map_idx]
                    if self._cache is not None
                    else self._load_npz(meta.npz_path)
                )
                d = arrs["density"]
                counts += np.bincount(d, minlength=5)[:5]
            return counts

    return _OnsetSequenceDataset()
