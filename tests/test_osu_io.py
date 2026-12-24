"""Unit tests for osu!mania .osu parser, writer, and Jack metrics."""

from pathlib import Path

from osu_jack.osu_io import (
    JackFilterConfig,
    build_mania_4k_beatmap,
    column_to_x,
    compute_jack_metrics,
    package_osz,
    parse_osu_text,
    write_osu_text,
    x_to_column,
)


def test_column_x_roundtrip() -> None:
    for col in range(4):
        x = column_to_x(col, 4)
        assert x_to_column(x, 4) == col
    assert [column_to_x(c, 4) for c in range(4)] == [64, 192, 320, 448]


def test_build_write_parse_roundtrip(tmp_path: Path) -> None:
    # 150 BPM -> 1 beat = 400ms, 1/4 beat = 100ms
    notes = []
    for step in range(160):
        t = 1000 + step * 100
        # Chordjack pattern alternating [0, 2] and [0, 3] (col 0 jacks every 100ms)
        if step % 2 == 0:
            notes.extend([(t, 0), (t, 2)])
        else:
            notes.extend([(t, 0), (t, 3)])

    bm = build_mania_4k_beatmap(
        notes=notes,
        audio_filename="audio.mp3",
        bpm=150.0,
        offset_ms=1000.0,
        title="Test Chordjack",
        artist="Tester",
    )
    text = write_osu_text(bm)
    parsed = parse_osu_text(text)

    assert parsed.mode == 3
    assert parsed.key_count == 4
    assert parsed.audio_filename == "audio.mp3"
    assert abs((parsed.primary_bpm or 0.0) - 150.0) < 0.01
    assert len(parsed.hit_objects) == len(notes)

    metrics = compute_jack_metrics(parsed, JackFilterConfig(min_notes=100))
    assert metrics.is_jack_candidate
    assert metrics.jack_note_ratio > 0.45
    assert metrics.jump_count == 160
    assert metrics.ln_notes == 0

    # Test .osz packaging
    osu_path = tmp_path / "test.osu"
    audio_path = tmp_path / "audio.mp3"
    osu_path.write_text(text, encoding="utf-8")
    audio_path.write_bytes(b"ID3dummy")
    osz = package_osz([osu_path], audio_path, tmp_path / "out.osz")
    assert osz.exists() and osz.stat().st_size > 0


def test_parse_long_notes_and_reject_high_ln() -> None:
    sample = """osu file format v14

[General]
AudioFilename: song.ogg
Mode: 3

[Metadata]
Title:LN Map

[Difficulty]
CircleSize:4

[TimingPoints]
0,400,4,2,0,70,1,0

[HitObjects]
64,192,1000,128,0,1500:0:0:0:0:
192,192,1600,1,0,0:0:0:0:
"""
    bm = parse_osu_text(sample)
    assert len(bm.hit_objects) == 2
    assert bm.hit_objects[0].is_long_note
    assert bm.hit_objects[0].end_time == 1500
    assert bm.hit_objects[0].column == 0
    assert not bm.hit_objects[1].is_long_note
    assert bm.hit_objects[1].column == 1

    metrics = compute_jack_metrics(bm, JackFilterConfig(min_notes=1, max_ln_ratio=0.1))
    assert not metrics.is_jack_candidate
    assert "ln_ratio" in metrics.reject_reason


def test_sanitize_filename_no_trailing_space_or_dot() -> None:
    from osu_jack.osu_io.lazer import sanitize_filename

    s = "A" * 79 + " B"
    res = sanitize_filename(s, max_len=80)
    assert not res.endswith((" ", "."))
