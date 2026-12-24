"""Unit tests for Week 3 dataset chunking, manifest filtering, and Model 1 metrics."""

import json
from pathlib import Path

import numpy as np

from osu_jack.models.dataset import (
    build_chunk_index,
    extract_chunk_arrays,
    load_manifest_records,
)
from osu_jack.models.metrics import compute_onset_eval_report


def test_load_manifest_skips_missing_npz(tmp_path: Path) -> None:
    cache_dir = tmp_path / "maps"
    cache_dir.mkdir()
    np.savez(
        cache_dir / "hash_ok.npz",
        spec_grid=np.zeros((4, 80, 300), dtype=np.float16),
        step_dt_ms=np.full(300, 50.0, dtype=np.float32),
        density=np.zeros(300, dtype=np.uint8),
        labels_4bit=np.zeros(300, dtype=np.uint8),
    )

    manifest = tmp_path / "dataset_manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "osu_hash": "hash_ok",
                        "split": "train",
                        "star_rating": 5.5,
                        "metrics": {"primary_bpm": 150.0},
                    }
                ),
                json.dumps(
                    {
                        "osu_hash": "hash_errored",
                        "split": "train",
                        "star_rating": 6.0,
                        "metrics": {"primary_bpm": 160.0},
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    items = load_manifest_records(manifest, cache_dir, split="train")
    assert len(items) == 1
    assert items[0].osu_hash == "hash_ok"
    assert items[0].n_steps == 300

    chunks = build_chunk_index(items, seq_len=256, stride=128)
    assert chunks == [(0, 0), (0, 44 + 84)] or chunks == [(0, 0), (0, 128)]


def test_extract_chunk_arrays_padding_and_mask() -> None:
    spec = np.ones((4, 80, 100), dtype=np.float16)
    dt = np.full(100, 60.0, dtype=np.float32)
    density = np.ones(100, dtype=np.uint8) * 2
    labels = np.ones(100, dtype=np.uint8) * 5

    chunk = extract_chunk_arrays(
        spec_grid=spec,
        step_dt_ms=dt,
        density=density,
        labels_4bit=labels,
        star_rating=6.0,
        bpm=160.0,
        start=0,
        seq_len=128,
    )
    assert chunk["spec"].shape == (4, 80, 128)
    assert chunk["cond"].shape == (128, 3)
    assert int(chunk["valid_mask"].sum()) == 100
    assert not chunk["valid_mask"][100]
    assert np.allclose(chunk["cond"][0], [0.6, 0.8, 0.4])


def test_compute_onset_eval_report_ignores_masked_padding() -> None:
    targets = np.array([[0, 1, 2, 0, 3, 4]], dtype=np.int64)
    preds = np.array([[0, 1, 1, 0, 3, 0]], dtype=np.int64)
    mask = np.array([[True, True, True, True, True, False]], dtype=bool)

    rep = compute_onset_eval_report(preds, targets, valid_mask=mask)
    assert rep.total_steps == 5
    # Onset on first 5 steps: targets=[F,T,T,F,T], preds=[F,T,T,F,T] -> perfect onset F1 = 1.0
    assert rep.onset_f1 == 1.0
    # Density acc: 4/5 = 0.8
    assert np.isclose(rep.density_accuracy, 0.8)
