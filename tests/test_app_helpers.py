"""Unit tests for local Windows GUI helpers and state persistence."""

from __future__ import annotations

from pathlib import Path

from osu_jack.app_gui import (
    detect_runtime_capabilities,
    find_default_checkpoint,
    load_app_state,
    save_app_state,
)


def test_find_default_checkpoint_picks_first_existing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    p2 = tmp_path / "checkpoints" / "model1" / "best_onset.pt"
    p2.parent.mkdir(parents=True)
    p2.write_bytes(b"ckpt")

    picked = find_default_checkpoint(
        (
            "checkpoints/exp_reg_aug/best_onset.pt",
            "checkpoints/model1/best_onset.pt",
        )
    )
    assert Path(picked) == Path("checkpoints/model1/best_onset.pt")


def test_save_and_load_app_state_roundtrip(tmp_path: Path) -> None:
    state_file = tmp_path / "outputs" / ".app_state.json"
    payload = {"m1": "a.pt", "m2": "b.pt", "sr": 6.8, "jack": 0.6}
    save_app_state(payload, state_path=state_file)
    loaded = load_app_state(state_path=state_file)
    assert loaded == payload


def test_detect_runtime_capabilities_timing_anlyz_requires_bass_dll(tmp_path: Path) -> None:
    exe = tmp_path / "TimingAnlyz 0.32.4.exe"
    exe.write_bytes(b"")
    caps_no_dll = detect_runtime_capabilities(timing_exe=exe)
    assert caps_no_dll.timing_anlyz_ready is False
