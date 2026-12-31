"""Unit tests for local Windows GUI helpers and state persistence."""

from __future__ import annotations

from pathlib import Path

from osu_jack.app_gui import (
    detect_runtime_capabilities,
    find_default_checkpoint,
    load_app_state,
    save_app_state,
)
from osu_jack.osu_io.writer import (
    build_mania_4k_beatmap,
    list_osz_difficulties,
    package_or_merge_osz,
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


def test_package_or_merge_osz_groups_same_song_diffs_and_dedupes_version(tmp_path: Path) -> None:
    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"fake-mp3-data-12345")
    out_osz = tmp_path / "song_AI_Jack.osz"

    bm1 = build_mania_4k_beatmap([(500, 0), (700, 1)], "song.mp3", bpm=150.0, version="SR6.5 J55%")
    package_or_merge_osz(bm1, audio, out_osz, osu_stem="Song", merge_existing=True)

    # Same base version should auto-suffix #2 and keep both diffs inside the same .osz
    bm2 = build_mania_4k_beatmap([(500, 2), (700, 3)], "song.mp3", bpm=150.0, version="SR6.5 J55%")
    package_or_merge_osz(bm2, audio, out_osz, osu_stem="Song", merge_existing=True)

    # Different version name also merges cleanly
    bm3 = build_mania_4k_beatmap([(500, 0), (500, 3)], "song.mp3", bpm=150.0, version="SR7.2 J70%")
    package_or_merge_osz(bm3, audio, out_osz, osu_stem="Song", merge_existing=True)

    assert list_osz_difficulties(out_osz) == ["SR6.5 J55%", "SR6.5 J55% #2", "SR7.2 J70%"]

    # Switching to a different audio file must not keep stale charts from the previous song
    other_audio = tmp_path / "other.mp3"
    other_audio.write_bytes(b"different-audio")
    bm4 = build_mania_4k_beatmap([(400, 1)], "other.mp3", bpm=160.0, version="OtherDiff")
    package_or_merge_osz(bm4, other_audio, out_osz, osu_stem="Other", merge_existing=True)
    assert list_osz_difficulties(out_osz) == ["OtherDiff"]


def test_select_audio_file_resets_previous_song_timing(tmp_path: Path, monkeypatch) -> None:
    from osu_jack.app_gui import JackMapperApp

    monkeypatch.chdir(tmp_path)
    s1 = tmp_path / "song_one.mp3"
    s2 = tmp_path / "song_two.mp3"
    s1.write_bytes(b"1")
    s2.write_bytes(b"2")

    app = JackMapperApp(tmp_path)
    try:
        app.select_audio_file(s1)
        app.var_bpm.set("150.000")
        app.var_offset.set("12.0")
        app.var_diff_name.set("Custom1")
        assert app.var_title.get() == "song_one"

        # Switching to a second song must clear the previous song's BPM, Offset, Title & Diff
        app.select_audio_file(s2)
        assert app.var_title.get() == "song_two"
        assert app.var_bpm.get() == ""
        assert app.var_offset.get() == ""
        assert app.var_diff_name.get() == ""
    finally:
        app.destroy()


