"""Event-level dataset and sequence extraction for Model 2 (Pattern Generator)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class PatternSampleMeta:
    """Metadata linking a cached .npz map to its Jack conditioning attributes."""

    osu_hash: str
    split: str
    npz_path: Path
    title: str
    artist: str
    difficulty_name: str
    star_rating: float
    bpm: float
    jack_note_ratio: float
    n_events: int


def load_pattern_manifest_records(
    manifest_path: Path,
    maps_cache_dir: Path,
    split: str | None = None,
) -> list[PatternSampleMeta]:
    """Loads manifest entries with cached .npz files and counts active note events."""
    items: list[PatternSampleMeta] = []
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
                n_events = int(np.sum(data["density"] > 0))
            if n_events < 8:
                continue

            metrics = rec.get("metrics", {})
            items.append(
                PatternSampleMeta(
                    osu_hash=osu_hash,
                    split=rec_split,
                    npz_path=npz_path,
                    title=rec.get("title", ""),
                    artist=rec.get("artist", ""),
                    difficulty_name=rec.get("difficulty_name", ""),
                    star_rating=float(rec.get("star_rating") or 5.0),
                    bpm=float(metrics.get("primary_bpm") or 150.0),
                    jack_note_ratio=float(metrics.get("jack_note_ratio") or 0.45),
                    n_events=n_events,
                )
            )
    return items


def extract_note_events_from_grid(
    spec_grid: np.ndarray,
    grid_times_ms: np.ndarray,
    labels_4bit: np.ndarray,
    density: np.ndarray,
    star_rating: float,
    bpm: float,
    jack_note_ratio: float,
    audio_window: int = 3,
    event_indices: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extracts event-level local audio windows, delta_t, density, and 4-bit states."""
    if event_indices is None:
        event_indices = np.flatnonzero(density > 0)

    n_ev = len(event_indices)
    n_ch, n_mels, total_steps = spec_grid.shape
    half_w = audio_window // 2

    audio_win = np.zeros((n_ev, n_ch, n_mels, audio_window), dtype=np.float32)
    for k, t_idx in enumerate(event_indices):
        for offset_i, rel in enumerate(range(-half_w, half_w + 1)):
            if offset_i >= audio_window:
                break
            src_idx = int(np.clip(int(t_idx) + rel, 0, max(0, total_steps - 1)))
            if total_steps > 0:
                audio_win[k, :, :, offset_i] = spec_grid[:, :, src_idx].astype(np.float32)

    ev_times = grid_times_ms[event_indices].astype(np.float32) if n_ev > 0 else np.zeros(0, dtype=np.float32)
    delta_t_ms = np.zeros(n_ev, dtype=np.float32)
    if n_ev > 0:
        delta_t_ms[0] = 200.0
        if n_ev > 1:
            delta_t_ms[1:] = np.maximum(1.0, np.diff(ev_times))
    delta_t_norm = (np.log1p(delta_t_ms) / 6.0).astype(np.float32)

    ev_density = np.clip(density[event_indices].astype(np.int64), 1, 4)
    target_state = np.clip(labels_4bit[event_indices].astype(np.int64), 0, 15)

    prev_state = np.zeros(n_ev, dtype=np.int64)
    if n_ev > 1:
        prev_state[1:] = target_state[:-1]

    cond = np.zeros((n_ev, 3), dtype=np.float32)
    cond[:, 0] = star_rating / 10.0
    cond[:, 1] = bpm / 200.0
    cond[:, 2] = jack_note_ratio

    return {
        "audio_win": audio_win,
        "prev_state": prev_state,
        "density": ev_density,
        "delta_t": delta_t_norm,
        "cond": cond,
        "target_state": target_state,
    }


def slice_pattern_chunk(
    events: dict[str, np.ndarray],
    start: int,
    seq_len: int,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Slices and right-pads a note-event sequence chunk of length `seq_len`."""
    total_ev = int(events["target_state"].shape[0])
    end = min(start + seq_len, total_ev)
    valid_len = max(0, end - start)

    _, n_ch, n_mels, audio_w = events["audio_win"].shape
    audio_out = np.zeros((seq_len, n_ch, n_mels, audio_w), dtype=np.float32)
    prev_out = np.zeros((seq_len,), dtype=np.int64)
    dens_out = np.ones((seq_len,), dtype=np.int64)
    dt_out = np.zeros((seq_len,), dtype=np.float32)
    cond_out = np.zeros((seq_len, 3), dtype=np.float32)
    targ_out = np.zeros((seq_len,), dtype=np.int64)
    mask_out = np.zeros((seq_len,), dtype=bool)

    if valid_len > 0:
        audio_slice = events["audio_win"][start:end].copy()
        if augment:
            gen = rng if rng is not None else np.random.default_rng()
            gains = gen.uniform(0.9, 1.1, size=(1, n_ch, 1, 1)).astype(np.float32)
            audio_slice *= gains
            audio_slice += gen.normal(0.0, 0.03, size=audio_slice.shape).astype(np.float32)

        audio_out[:valid_len] = audio_slice
        prev_out[:valid_len] = events["prev_state"][start:end]
        # Force BOS token at chunk start if start > 0? Keep actual prev_state when available!
        dens_out[:valid_len] = events["density"][start:end]
        dt_out[:valid_len] = events["delta_t"][start:end]
        cond_out[:valid_len] = events["cond"][start:end]
        targ_out[:valid_len] = events["target_state"][start:end]
        mask_out[:valid_len] = True

    return {
        "audio_win": audio_out,
        "prev_state": prev_out,
        "density": dens_out,
        "delta_t": dt_out,
        "cond": cond_out,
        "target_state": targ_out,
        "valid_mask": mask_out,
    }


def sample_random_generation_specs(
    manifest_path: Path,
    maps_cache_dir: Path,
    dataset_dir: Path,
    count: int = 5,
    splits: tuple[str, ...] = ("test",),
    sr_range: tuple[float, float] = (4.5, 7.5),
    jack_range: tuple[float, float] = (0.35, 0.85),
    temp_range: tuple[float, float] = (0.75, 1.10),
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Randomly picks available songs and samples diverse (SR, jack_ratio, temperature) specs."""
    pool: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if splits and rec.get("split", "train") not in splits:
                continue
            npz_path = maps_cache_dir / f"{rec['osu_hash']}.npz"
            audio_path = dataset_dir / rec["audio_relpath"]
            if npz_path.exists() and audio_path.exists():
                pool.append(rec)

    if not pool:
        raise RuntimeError(f"No cached maps with audio found for splits={splits}")

    rng = np.random.default_rng(seed)
    n_pick = max(1, count)
    replace = n_pick > len(pool)
    chosen_indices = rng.choice(len(pool), size=n_pick, replace=replace)

    specs: list[dict[str, Any]] = []
    for i, idx in enumerate(chosen_indices):
        rec = pool[int(idx)]
        sr = round(float(rng.uniform(sr_range[0], sr_range[1])), 2)
        jr = round(float(rng.uniform(jack_range[0], jack_range[1])), 2)
        temp = round(float(rng.uniform(temp_range[0], temp_range[1])), 2)
        specs.append(
            {
                "slot": i + 1,
                "record": rec,
                "npz_path": maps_cache_dir / f"{rec['osu_hash']}.npz",
                "audio_path": dataset_dir / rec["audio_relpath"],
                "star_rating": sr,
                "jack_ratio": jr,
                "temperature": temp,
                "seed": int(rng.integers(0, 2**31 - 1)),
            }
        )
    return specs


def build_pattern_chunk_index(
    items: list[PatternSampleMeta],
    seq_len: int = 256,
    stride: int = 128,
) -> list[tuple[int, int]]:
    chunks: list[tuple[int, int]] = []
    for map_idx, item in enumerate(items):
        if item.n_events <= seq_len:
            chunks.append((map_idx, 0))
            continue
        start = 0
        while start < item.n_events:
            chunks.append((map_idx, start))
            if start + seq_len >= item.n_events:
                break
            start += stride
    return chunks


def make_torch_pattern_dataset(
    items: list[PatternSampleMeta],
    seq_len: int = 256,
    stride: int = 128,
    audio_window: int = 3,
    preload: bool = True,
    augment: bool = False,
) -> Any:
    """Constructs a PyTorch Dataset for Model 2 autoregressive pattern generation."""
    import torch
    from torch.utils.data import Dataset

    chunks = build_pattern_chunk_index(items, seq_len=seq_len, stride=stride)

    class _PatternDataset(Dataset):
        def __init__(self) -> None:
            self.items = items
            self.chunks = chunks
            self.seq_len = seq_len
            self.audio_window = audio_window
            self.augment = augment
            self.rng = np.random.default_rng()
            self._cache: list[dict[str, np.ndarray]] | None = None
            if preload:
                self._cache = [self._load_events(it) for it in items]

        def _load_events(self, meta: PatternSampleMeta) -> dict[str, np.ndarray]:
            with np.load(meta.npz_path) as data:
                return extract_note_events_from_grid(
                    spec_grid=data["spec_grid"],
                    grid_times_ms=data["grid_times_ms"],
                    labels_4bit=data["labels_4bit"],
                    density=data["density"],
                    star_rating=meta.star_rating,
                    bpm=meta.bpm,
                    jack_note_ratio=meta.jack_note_ratio,
                    audio_window=self.audio_window,
                )

        def __len__(self) -> int:
            return len(self.chunks)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            map_idx, start = self.chunks[idx]
            meta = self.items[map_idx]
            ev = self._cache[map_idx] if self._cache is not None else self._load_events(meta)

            if self.augment and meta.n_events > self.seq_len:
                shift = int(self.rng.integers(-24, 25))
                start = max(0, min(start + shift, meta.n_events - self.seq_len))

            chunk = slice_pattern_chunk(
                events=ev,
                start=start,
                seq_len=self.seq_len,
                augment=self.augment,
                rng=self.rng,
            )
            return {
                "audio_win": torch.from_numpy(chunk["audio_win"]),
                "prev_state": torch.from_numpy(chunk["prev_state"]),
                "density": torch.from_numpy(chunk["density"]),
                "delta_t": torch.from_numpy(chunk["delta_t"]),
                "cond": torch.from_numpy(chunk["cond"]),
                "target_state": torch.from_numpy(chunk["target_state"]),
                "valid_mask": torch.from_numpy(chunk["valid_mask"]),
            }

    return _PatternDataset()
