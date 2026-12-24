"""Unit tests for beat-synchronous grid generation and Mel-spectrogram alignment."""

import numpy as np

from osu_jack.audio.grid import align_mel_to_grid, build_beat_grid, encode_beatmap_to_grid
from osu_jack.osu_io import build_mania_4k_beatmap


def test_build_beat_grid_and_encode_labels() -> None:
    # 150 BPM -> 1 beat = 400ms, 1/8 beat = 50ms, 1/4 beat = 100ms
    notes = [
        (1000, 0),
        (1000, 2),  # Jump (bitmask 0b0101 = 5, density = 2)
        (1100, 0),
        (1100, 1),
        (1100, 3),  # Hand (bitmask 0b1011 = 11, density = 3)
        (1200, 0),  # Single (bitmask 0b0001 = 1, density = 1)
    ]
    bm = build_mania_4k_beatmap(notes=notes, audio_filename="a.mp3", bpm=150.0, offset_ms=1000.0)
    grid = encode_beatmap_to_grid(bm, duration_ms=1500.0, subdivision=8)

    assert grid.mapped_notes == 6
    assert grid.dropped_notes == 0
    assert grid.collided_notes == 0
    assert np.allclose(grid.step_dt_ms, 50.0)

    idx_1000 = int(np.argmin(np.abs(grid.grid_times_ms - 1000.0)))
    idx_1100 = int(np.argmin(np.abs(grid.grid_times_ms - 1100.0)))
    idx_1200 = int(np.argmin(np.abs(grid.grid_times_ms - 1200.0)))

    assert grid.labels_4bit[idx_1000] == 5
    assert grid.density[idx_1000] == 2
    assert grid.labels_4bit[idx_1100] == 11
    assert grid.density[idx_1100] == 3
    assert grid.labels_4bit[idx_1200] == 1
    assert grid.density[idx_1200] == 1


def test_align_mel_to_grid_shape_and_interpolation() -> None:
    bm = build_mania_4k_beatmap(
        notes=[(1000, 0)], audio_filename="a.mp3", bpm=120.0, offset_ms=0.0
    )
    grid_times, _ = build_beat_grid(bm, duration_ms=1000.0, subdivision=4)

    # Synthetic 4-ch mel spectrogram where values increase linearly with frame index
    n_frames = 200
    mel = np.broadcast_to(
        np.arange(n_frames, dtype=np.float32)[None, None, :],
        (4, 80, n_frames),
    ).copy()

    aligned = align_mel_to_grid(mel, grid_times, sample_rate=44100, hop_length=512)
    assert aligned.shape == (4, 80, len(grid_times))
    # Monotonic across time steps
    assert np.all(np.diff(aligned[0, 0]) >= 0)
