"""Unit tests for Model 1 augmentation, Model 2 event extraction, snap, and playability."""

from pathlib import Path

import numpy as np

from osu_jack.audio.beat_tracker import run_timing_anlyz
from osu_jack.models.dataset import augment_spec_numpy
from osu_jack.models.pattern_dataset import (
    extract_note_events_from_grid,
    sample_random_generation_specs,
    slice_pattern_chunk,
)
from osu_jack.postprocess import (
    PlayabilityConfig,
    apply_phrase_consistency,
    compute_energy_envelope,
    detect_kiai_sections,
    enforce_playability,
    mirror_4bit_state,
    snap_times_to_grid,
)


def test_augment_spec_preserves_shape_and_padding() -> None:
    spec = np.ones((4, 80, 128), dtype=np.float32)
    spec[:, :, 100:] = 0.0
    rng = np.random.default_rng(123)
    aug = augment_spec_numpy(spec, valid_len=100, rng=rng)
    assert aug.shape == spec.shape
    assert np.all(aug[:, :, 100:] == 0.0)
    assert not np.allclose(aug[:, :, :100], spec[:, :, :100])


def test_extract_note_events_and_slice_chunk() -> None:
    spec = np.random.default_rng(0).normal(size=(4, 80, 50)).astype(np.float16)
    grid_times = np.arange(50, dtype=np.float32) * 50.0  # 50ms per 1/8 beat (150 BPM)
    density = np.zeros(50, dtype=np.uint8)
    labels = np.zeros(50, dtype=np.uint8)

    # Place 4 note events at indices 5, 7, 10, 12
    density[[5, 7, 10, 12]] = [2, 2, 1, 3]
    labels[[5, 7, 10, 12]] = [5, 9, 1, 11]

    ev = extract_note_events_from_grid(
        spec_grid=spec,
        grid_times_ms=grid_times,
        labels_4bit=labels,
        density=density,
        star_rating=6.0,
        bpm=150.0,
        jack_note_ratio=0.55,
        audio_window=3,
    )
    assert ev["audio_win"].shape == (4, 4, 80, 3)
    assert ev["prev_state"].tolist() == [0, 5, 9, 1]
    assert ev["target_state"].tolist() == [5, 9, 1, 11]
    assert ev["density"].tolist() == [2, 2, 1, 3]

    chunk = slice_pattern_chunk(ev, start=0, seq_len=8)
    assert int(chunk["valid_mask"].sum()) == 4
    assert chunk["target_state"][:4].tolist() == [5, 9, 1, 11]


def test_snap_times_to_grid() -> None:
    # 150 BPM -> 1 beat = 400ms, 1/4 = 100ms, 1/8 = 50ms, 1/12 = 33.33ms
    raw = [1002.0, 1098.0, 1149.0, 1234.0]
    snapped = snap_times_to_grid(raw, bpm=150.0, offset_ms=1000.0, divisors=(4, 8, 12))
    assert snapped == [1000, 1100, 1150, 1233]


def test_enforce_playability_min_interval_and_anchor_cap() -> None:
    # Same column 0 repeated every 40ms -> violates min_same_col_ms=75ms!
    events = [(1000 + i * 40, 0b0001) for i in range(10)]
    cfg = PlayabilityConfig(min_same_col_ms=75.0, max_hand_imbalance=0.70, max_anchor_len=4)
    report = enforce_playability(events, cfg=cfg)

    assert report.adjusted_rows > 0
    assert report.min_col_interval_ms >= 75.0
    assert report.max_anchor_seen <= 4
    assert len(report.notes) == 10  # All single notes reassigned to valid columns without dropping


def test_run_timing_anlyz_missing_dll_returns_none(tmp_path: Path) -> None:
    fake_exe = tmp_path / "TimingAnlyz.exe"
    fake_exe.write_bytes(b"")
    # Missing BASS.dll -> safely returns None so pipeline falls back to librosa/manual
    assert run_timing_anlyz(tmp_path / "song.mp3", exe_path=fake_exe) is None


def test_sample_random_generation_specs_diversity(tmp_path: Path) -> None:
    import json

    maps_dir = tmp_path / "maps"
    ds_dir = tmp_path / "ds"
    maps_dir.mkdir()
    ds_dir.mkdir()

    recs = []
    for i in range(4):
        h = f"hash_{i}"
        (maps_dir / f"{h}.npz").write_bytes(b"x")
        (ds_dir / f"song_{i}.mp3").write_bytes(b"y")
        recs.append(
            json.dumps(
                {
                    "osu_hash": h,
                    "split": "test",
                    "audio_relpath": f"song_{i}.mp3",
                    "title": f"Song {i}",
                    "artist": "Artist",
                }
            )
        )
    manifest = tmp_path / "dataset_manifest.jsonl"
    manifest.write_text("\n".join(recs), encoding="utf-8")

    picked = sample_random_generation_specs(
        manifest_path=manifest,
        maps_cache_dir=maps_dir,
        dataset_dir=ds_dir,
        count=3,
        splits=("test",),
        sr_range=(4.5, 7.5),
        jack_range=(0.35, 0.85),
        temp_range=(0.75, 1.10),
        seed=42,
    )
    assert len(picked) == 3
    assert len({p["record"]["osu_hash"] for p in picked}) == 3
    assert all(4.5 <= p["star_rating"] <= 7.5 for p in picked)
    assert all(0.35 <= p["jack_ratio"] <= 0.85 for p in picked)


def test_energy_envelope_and_phrase_mirroring() -> None:
    # Build synthetic 96-step song: phrase 0 == phrase 2 (repeated section), phrase 1 is quiet
    rng = np.random.default_rng(7)
    motif = rng.normal(0.5, 0.2, size=(4, 80, 32)).astype(np.float32) + 1.0
    quiet = np.full((4, 80, 32), -1.2, dtype=np.float32)
    spec = np.concatenate([motif, quiet, motif], axis=2)  # (4, 80, 96)

    env = compute_energy_envelope(spec, smooth_steps=8)
    assert env.shape == (96,)
    assert float(env[48]) < float(env[16])  # quiet middle < energetic motif

    # Map motif in phrase 0, put random garbage in phrase 2 -> consistency should mirror phrase 0
    assert mirror_4bit_state(0b0001) == 0b1000
    assert mirror_4bit_state(0b0011) == 0b1100

    state_grid = np.zeros(96, dtype=np.int64)
    state_grid[0] = 0b0001
    state_grid[4] = 0b0101
    state_grid[64] = 0b1111  # noisy prediction at repeated phrase 2
    state_grid[68] = 0b0010

    out, copied = apply_phrase_consistency(
        state_grid=state_grid,
        spec_grid=spec,
        phrase_steps=32,
        similarity_threshold=0.90,
        preserve_prob=1.0,
        tail_keep_steps=8,
        seed=42,
    )
    assert copied >= 1
    # Phrase variation preserves chord density (popcount) while permuting columns
    assert int(out[64]).bit_count() == 1
    assert int(out[68]).bit_count() == 2


def test_detect_kiai_sections_sustained_and_bridges_gaps() -> None:
    # Two long high-energy sections separated by a brief 16-step dip should merge into one Kiai
    env = np.zeros(300, dtype=np.float32)
    env[20:40] = 0.70   # tiny 20-step spike (< 64) -> should be ignored
    env[80:160] = 0.75  # 80 steps high
    env[160:180] = 0.40 # 20-step dip (< 48) -> should be bridged
    env[180:260] = 0.80 # 80 steps high

    kiai = detect_kiai_sections(
        env,
        enter_thresh=0.62,
        exit_thresh=0.48,
        min_kiai_steps=64,
        min_gap_steps=48,
    )
    assert not np.any(kiai[20:40])
    assert np.all(kiai[80:260])


def test_enforce_playability_converts_split_jump_trill_to_two_hand_trill() -> None:
    # Strict >=4-row split-finger jump trill (1&3 <-> 2&4) at 100ms converts to 1&2 <-> 3&4,
    # while double-jacks and 3-hit chord transitions remain untouched!
    double_jacks = [(1000, 0b0101), (1120, 0b0101), (1240, 0b1010), (1360, 0b1010)]
    short_non_trill = [(1600, 0b0101), (1700, 0b1010), (1800, 0b1001)]
    strict_trill = [(2000 + i * 100, 0b0101 if i % 2 == 0 else 0b1010) for i in range(6)]
    report = enforce_playability(
        double_jacks + short_non_trill + strict_trill,
        cfg=PlayabilityConfig(min_same_col_ms=75.0),
    )

    by_t: dict[int, int] = {}
    for t, col in report.notes:
        by_t[t] = by_t.get(t, 0) | (1 << col)

    # Double-jacks & 3-hit transition remain exact
    assert [by_t[t] for t, _ in double_jacks] == [0b0101, 0b0101, 0b1010, 0b1010]
    assert [by_t[t] for t, _ in short_non_trill] == [0b0101, 0b1010, 0b1001]

    # Strict 6-row split-jump trill becomes two-hand jump trill (1&2 <-> 3&4)
    states = [by_t[2000 + i * 100] for i in range(6)]
    assert set(states) == {0b0011, 0b1100}
    assert all(states[i] != states[i - 1] for i in range(1, len(states)))
    assert report.min_col_interval_ms >= 75.0


def test_enforce_playability_converts_single_trill_to_stair_and_keeps_jacks() -> None:
    # Single-note cross-hand trill (1-3-1-3 = col 0 <-> col 2) followed by a genuine chordjack
    trill = [(1000 + i * 80, 0b0001 if i % 2 == 0 else 0b0100) for i in range(6)]
    chordjack = [(2000 + i * 120, 0b0011 if i < 2 else 0b1010) for i in range(4)]
    report = enforce_playability(trill + chordjack, cfg=PlayabilityConfig(min_same_col_ms=75.0))

    by_t: dict[int, int] = {}
    for t, col in report.notes:
        by_t[t] = by_t.get(t, 0) | (1 << col)

    # First 6 notes form a 4K stair visiting all 4 columns smoothly
    stair_cols = [next(c for c in range(4) if (by_t[1000 + i * 80] >> c) & 1) for i in range(6)]
    assert len(set(stair_cols[:4])) == 4
    assert all(((stair_cols[i] - stair_cols[i - 1]) % 4) in (1, 3) for i in range(1, 6))

    # Genuine chordjack at 2000ms+ retains repeated column jack (0b0011 -> 0b0011)
    assert by_t[2000] == 0b0011
    assert by_t[2120] == 0b0011

