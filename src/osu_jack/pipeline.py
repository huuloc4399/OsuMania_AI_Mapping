"""End-to-end two-stage inference pipeline: Audio/Grid -> Model 1 -> Model 2 -> .osu/.osz."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from osu_jack.models.onset_density import OnsetDensityNet
from osu_jack.models.pattern_dataset import (
    extract_note_events_from_grid,
    sample_random_generation_specs,
)
from osu_jack.models.pattern_gen import PatternGeneratorNet
from osu_jack.osu_io import (
    BeatmapData,
    JackFilterConfig,
    JackMetrics,
    build_mania_4k_beatmap,
    compute_jack_metrics,
    package_osz,
    write_osu_file,
)
from osu_jack.osu_io.lazer import sanitize_filename
from osu_jack.postprocess import (
    PlayabilityConfig,
    PlayabilityReport,
    enforce_playability,
    snap_times_to_grid,
)


@dataclass(slots=True)
class GenerationResult:
    beatmap: BeatmapData
    playability: PlayabilityReport
    jack_metrics: JackMetrics
    raw_onset_count: int


def load_model1(ckpt_path: Path, device: torch.device) -> OnsetDensityNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = ckpt["model_config"]
    model = OnsetDensityNet(
        in_channels=int(m.get("in_channels", 4)),
        n_mels=int(m.get("n_mels", 80)),
        cond_dim=int(m.get("cond_dim", 3)),
        hidden_dim=int(m.get("hidden_dim", 256)),
        num_layers=int(m.get("num_layers", 2)),
        dropout=float(m.get("dropout", 0.35)),
        num_classes=int(m.get("num_classes", 5)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def load_model2(ckpt_path: Path, device: torch.device) -> tuple[PatternGeneratorNet, int]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = ckpt["model_config"]
    audio_window = int(m.get("audio_window", 3))
    model = PatternGeneratorNet(
        vocab_size=int(m.get("vocab_size", 16)),
        in_channels=int(m.get("in_channels", 4)),
        n_mels=int(m.get("n_mels", 80)),
        audio_window=audio_window,
        cond_dim=int(m.get("cond_dim", 3)),
        d_model=int(m.get("d_model", 256)),
        nhead=int(m.get("nhead", 8)),
        num_layers=int(m.get("num_layers", 4)),
        dim_feedforward=int(m.get("dim_feedforward", 512)),
        dropout=float(m.get("dropout", 0.15)),
        max_seq_len=int(m.get("max_seq_len", 512)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, audio_window


def _predict_onset_and_density(
    logits: np.ndarray,
    onset_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    if onset_threshold is None:
        pred_cls = np.argmax(probs, axis=-1)
        return pred_cls > 0, pred_cls

    p_onset = 1.0 - probs[:, 0]
    on_mask = p_onset >= onset_threshold
    density = np.zeros(len(logits), dtype=np.int64)
    density[on_mask] = np.argmax(probs[on_mask, 1:], axis=-1) + 1
    return on_mask, density


@torch.no_grad()
def generate_jack_beatmap(
    spec_grid: np.ndarray,
    grid_times_ms: np.ndarray,
    step_dt_ms: np.ndarray,
    bpm: float,
    offset_ms: float,
    audio_filename: str,
    model1: OnsetDensityNet,
    model2: PatternGeneratorNet,
    audio_window: int = 3,
    star_rating: float = 5.5,
    jack_ratio_target: float = 0.55,
    onset_threshold: float | None = None,
    temperature: float = 0.9,
    top_k: int = 4,
    snap_divisors: tuple[int, ...] = (4, 8, 12),
    playability_cfg: PlayabilityConfig | None = None,
    title: str = "AI Jack 4K",
    artist: str = "Unknown",
    version: str = "AI Jack",
    seed: int | None = None,
) -> GenerationResult:
    """Runs Model 1 -> Model 2 -> Snap -> Playability Check to produce a 4K Jack BeatmapData."""
    device = next(model1.parameters()).device
    if seed is not None:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
    n_steps = spec_grid.shape[-1]

    cond1 = np.zeros((n_steps, 3), dtype=np.float32)
    cond1[:, 0] = star_rating / 10.0
    cond1[:, 1] = bpm / 200.0
    cond1[:, 2] = step_dt_ms.astype(np.float32) / 150.0

    spec_t = torch.from_numpy(spec_grid.astype(np.float32)).unsqueeze(0).to(device)
    cond1_t = torch.from_numpy(cond1).unsqueeze(0).to(device)
    logits1 = model1(spec_t, cond1_t)[0].cpu().numpy()

    on_mask, pred_density = _predict_onset_and_density(logits1, onset_threshold=onset_threshold)
    onset_indices = np.flatnonzero(on_mask)

    if len(onset_indices) == 0:
        empty_bm = build_mania_4k_beatmap(
            notes=[],
            audio_filename=audio_filename,
            bpm=bpm,
            offset_ms=offset_ms,
            title=title,
            artist=artist,
            version=version,
        )
        return GenerationResult(
            beatmap=empty_bm,
            playability=PlayabilityReport(0, 0, 0, 0.5, 0.0, 0, []),
            jack_metrics=compute_jack_metrics(empty_bm, JackFilterConfig(min_notes=0, min_jack_density=0.0)),
            raw_onset_count=0,
        )

    dummy_labels = np.zeros(n_steps, dtype=np.uint8)
    ev = extract_note_events_from_grid(
        spec_grid=spec_grid,
        grid_times_ms=grid_times_ms,
        labels_4bit=dummy_labels,
        density=pred_density,
        star_rating=star_rating,
        bpm=bpm,
        jack_note_ratio=jack_ratio_target,
        audio_window=audio_window,
        event_indices=onset_indices,
    )

    states_4bit, probs2 = model2.generate(
        audio_win=torch.from_numpy(ev["audio_win"]).to(device),
        density=torch.from_numpy(ev["density"]).to(device),
        delta_t=torch.from_numpy(ev["delta_t"]).to(device),
        cond=torch.from_numpy(ev["cond"]).to(device),
        temperature=temperature,
        top_k=top_k,
    )

    raw_times = [float(grid_times_ms[i]) for i in onset_indices]
    snapped_times = snap_times_to_grid(raw_times, bpm=bpm, offset_ms=offset_ms, divisors=snap_divisors)

    # Align snapped times with states (if two events snapped to same timestamp, keep first)
    ev_pairs: list[tuple[int, int]] = []
    ev_probs: list[np.ndarray] = []
    seen_t: set[int] = set()
    for raw_t, state, prob_row in zip(raw_times, states_4bit, probs2, strict=False):
        t_snap = snap_times_to_grid([raw_t], bpm=bpm, offset_ms=offset_ms, divisors=snap_divisors)[0]
        if t_snap in seen_t:
            continue
        seen_t.add(t_snap)
        ev_pairs.append((t_snap, int(state)))
        ev_probs.append(prob_row)

    _ = snapped_times
    play_report = enforce_playability(
        events=ev_pairs,
        state_probs=np.asarray(ev_probs, dtype=np.float32) if ev_probs else None,
        cfg=playability_cfg or PlayabilityConfig(),
    )

    bm = build_mania_4k_beatmap(
        notes=play_report.notes,
        audio_filename=audio_filename,
        bpm=bpm,
        offset_ms=offset_ms,
        title=title,
        artist=artist,
        version=version,
    )
    jm = compute_jack_metrics(bm, JackFilterConfig(min_notes=1, min_jack_density=0.0))
    return GenerationResult(
        beatmap=bm,
        playability=play_report,
        jack_metrics=jm,
        raw_onset_count=len(onset_indices),
    )


def generate_random_test_maps(
    manifest_path: Path,
    maps_cache_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    model1: OnsetDensityNet,
    model2: PatternGeneratorNet,
    audio_window: int = 3,
    count: int = 5,
    splits: tuple[str, ...] = ("test",),
    sr_range: tuple[float, float] = (4.5, 7.5),
    jack_range: tuple[float, float] = (0.35, 0.85),
    temp_range: tuple[float, float] = (0.75, 1.10),
    onset_threshold: float | None = None,
    top_k: int = 4,
    snap_divisors: tuple[int, ...] = (4, 8, 12),
    playability_cfg: PlayabilityConfig | None = None,
    seed: int | None = None,
) -> list[dict]:
    """Randomly samples songs & generation settings and exports N distinct .osz test maps."""
    specs = sample_random_generation_specs(
        manifest_path=manifest_path,
        maps_cache_dir=maps_cache_dir,
        dataset_dir=dataset_dir,
        count=count,
        splits=splits,
        sr_range=sr_range,
        jack_range=jack_range,
        temp_range=temp_range,
        seed=seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []

    for item in specs:
        rec = item["record"]
        with np.load(item["npz_path"]) as data:
            spec_grid = data["spec_grid"].astype(np.float32)
            grid_times_ms = data["grid_times_ms"].astype(np.float32)
            step_dt_ms = data["step_dt_ms"].astype(np.float32)
            bpm = float(data["bpm"])
        offset_ms = float(grid_times_ms[0]) if len(grid_times_ms) else 0.0

        audio_path: Path = item["audio_path"]
        title = rec.get("title") or audio_path.stem
        artist = rec.get("artist") or "AI Generated"
        sr = float(item["star_rating"])
        jr = float(item["jack_ratio"])
        temp = float(item["temperature"])

        res = generate_jack_beatmap(
            spec_grid=spec_grid,
            grid_times_ms=grid_times_ms,
            step_dt_ms=step_dt_ms,
            bpm=bpm,
            offset_ms=offset_ms,
            audio_filename=audio_path.name,
            model1=model1,
            model2=model2,
            audio_window=audio_window,
            star_rating=sr,
            jack_ratio_target=jr,
            onset_threshold=onset_threshold,
            temperature=temp,
            top_k=top_k,
            snap_divisors=snap_divisors,
            playability_cfg=playability_cfg,
            title=title,
            artist=artist,
            version=f"AI-Jack-SR{sr:.1f}-J{jr:.2f}",
            seed=int(item["seed"]),
        )

        osz_name = sanitize_filename(
            f"{item['slot']:02d}_{artist}_{title}_SR{sr:.1f}_J{jr:.2f}", max_len=90
        ) + ".osz"
        out_osz = output_dir / osz_name

        with tempfile.TemporaryDirectory() as tmp:
            osu_name = sanitize_filename(f"{title}_SR{sr:.1f}") + ".osu"
            osu_path = Path(tmp) / osu_name
            write_osu_file(res.beatmap, osu_path)
            package_osz([osu_path], audio_path, out_osz)

        summaries.append(
            {
                "slot": item["slot"],
                "osz_file": str(out_osz),
                "title": title,
                "artist": artist,
                "split": rec.get("split"),
                "bpm": round(bpm, 2),
                "target_sr": sr,
                "target_jack_ratio": jr,
                "temperature": temp,
                "total_notes": len(res.playability.notes),
                "actual_jack_ratio": round(res.jack_metrics.jack_note_ratio, 3),
                "min_col_interval_ms": round(res.playability.min_col_interval_ms, 1),
                "left_ratio": round(res.playability.final_left_ratio, 3),
                "max_anchor_seen": res.playability.max_anchor_seen,
                "chords": {
                    "single": res.jack_metrics.single_count,
                    "jump": res.jack_metrics.jump_count,
                    "hand": res.jack_metrics.hand_count,
                    "quad": res.jack_metrics.quad_count,
                },
            }
        )

    summary_path = output_dir / "random_tests_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    return summaries
