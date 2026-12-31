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
    TimingPoint,
    build_mania_4k_beatmap,
    compute_jack_metrics,
    package_osz,
    write_osu_file,
)
from osu_jack.osu_io.lazer import sanitize_filename
from osu_jack.postprocess import (
    PlayabilityConfig,
    PlayabilityReport,
    apply_phrase_consistency,
    compute_energy_envelope,
    detect_kiai_sections,
    enforce_playability,
    snap_times_to_grid,
)


@dataclass(slots=True)
class GenerationResult:
    beatmap: BeatmapData
    playability: PlayabilityReport
    jack_metrics: JackMetrics
    raw_onset_count: int
    copied_phrases: int = 0
    kiai_ratio: float = 0.0


def prepare_audio_grid_from_file(
    audio_path: Path,
    audio_cfg: dict,
    device: str | torch.device = "cuda",
    manual_bpm: float | None = None,
    manual_offset_ms: float | None = None,
    use_timing_anlyz: bool = True,
    separator: object | None = None,
    stems_cache: tuple[torch.Tensor, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, tuple[torch.Tensor, int]]:
    """Separates 4 stems (or reuses cached stems) and aligns Log-Mel to the beat grid."""
    from osu_jack.audio.beat_tracker import estimate_bpm_and_offset
    from osu_jack.audio.features import SpectrogramConfig, compute_4ch_log_mel
    from osu_jack.audio.grid import align_mel_to_grid, build_beat_grid
    from osu_jack.audio.separator import DemucsSeparator

    spec_cfg = SpectrogramConfig.from_dict(audio_cfg)
    subdivision = int(audio_cfg.get("grid", {}).get("subdivision", 8))
    demucs_cfg = audio_cfg.get("demucs", {})

    bpm, offset_ms = estimate_bpm_and_offset(
        audio_path,
        manual_bpm=manual_bpm,
        manual_offset_ms=manual_offset_ms,
        use_timing_anlyz=use_timing_anlyz,
    )

    if stems_cache is None:
        sep = separator or DemucsSeparator(
            model_name=str(demucs_cfg.get("model_name", "htdemucs")),
            device=str(device),
            shifts=int(demucs_cfg.get("shifts", 1)),
            overlap=float(demucs_cfg.get("overlap", 0.25)),
        )
        stems, stems_sr = sep.separate_file(audio_path)
    else:
        stems, stems_sr = stems_cache

    mel_4ch, duration_ms = compute_4ch_log_mel(stems, stems_sr, spec_cfg)
    dummy_bm = BeatmapData(
        timing_points=[TimingPoint(time=offset_ms, beat_length=60000.0 / bpm, uninherited=True)]
    )
    grid_times_ms, step_dt_ms = build_beat_grid(
        dummy_bm, duration_ms=duration_ms, subdivision=subdivision
    )
    spec_grid = align_mel_to_grid(
        mel_4ch, grid_times_ms, sample_rate=spec_cfg.sample_rate, hop_length=spec_cfg.hop_length
    )
    return spec_grid, grid_times_ms, step_dt_ms, bpm, offset_ms, (stems, stems_sr)


def export_generation_to_osz(
    result: GenerationResult,
    audio_path: Path,
    out_osz: Path,
    osu_stem: str | None = None,
) -> Path:
    """Writes .osu into a temporary directory and packages the .osz archive cleanly."""
    stem = osu_stem or result.beatmap.metadata.get("Title") or audio_path.stem
    osu_name = sanitize_filename(f"{stem}_AI_Jack") + ".osu"
    with tempfile.TemporaryDirectory() as tmp:
        osu_path = Path(tmp) / osu_name
        write_osu_file(result.beatmap, osu_path)
        return package_osz([osu_path], audio_path, out_osz)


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
    energy_env: np.ndarray | None = None,
    is_kiai: np.ndarray | None = None,
    kiai_density_boost: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    adj = logits.astype(np.float32).copy()
    if energy_env is not None and len(energy_env) == len(adj) and kiai_density_boost > 0:
        # Modulate dense/chord classes vs calm sections based on song highlight energy
        delta = (energy_env - 0.5) * kiai_density_boost
        adj[:, 2:] += delta[:, None]
        adj[:, 0] -= 0.35 * delta

    if is_kiai is not None and len(is_kiai) == len(adj) and kiai_density_boost > 0:
        # Inside sustained Kiai sections, strongly favor chordjacks (jump/hand/quad) over lone singles
        k_mask = is_kiai.astype(bool)
        adj[k_mask, 1] -= 0.25 * kiai_density_boost
        adj[k_mask, 2] += 1.25 * kiai_density_boost
        adj[k_mask, 3] += 1.25 * kiai_density_boost
        adj[k_mask, 4] += 0.70 * kiai_density_boost

    shifted = adj - adj.max(axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    if onset_threshold is None:
        pred_cls = np.argmax(probs, axis=-1)
        return pred_cls > 0, pred_cls

    p_onset = 1.0 - probs[:, 0]
    on_mask = p_onset >= onset_threshold
    density = np.zeros(len(adj), dtype=np.int64)
    density[on_mask] = np.argmax(probs[on_mask, 1:], axis=-1) + 1
    return on_mask, density


def _build_kiai_timing_points(
    grid_times_ms: np.ndarray,
    is_kiai: np.ndarray,
) -> list[TimingPoint]:
    """Generates inherited green TimingPoints toggling Kiai flashes on highlight sections."""
    points: list[TimingPoint] = []
    if len(grid_times_ms) == 0 or len(is_kiai) != len(grid_times_ms):
        return points
    in_kiai = False
    for idx, flag in enumerate(is_kiai):
        if bool(flag) != in_kiai:
            in_kiai = bool(flag)
            points.append(
                TimingPoint(
                    time=round(float(grid_times_ms[idx])),
                    beat_length=-100.0,
                    meter=4,
                    sample_set=2,
                    sample_index=0,
                    volume=70,
                    uninherited=False,
                    effects=1 if in_kiai else 0,
                )
            )
    return points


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
    star_rating: float = 6.5,
    jack_ratio_target: float = 0.55,
    onset_threshold: float | None = 0.42,
    temperature: float = 0.55,
    top_k: int = 3,
    snap_divisors: tuple[int, ...] = (4, 8, 12),
    playability_cfg: PlayabilityConfig | None = None,
    stem_balance: tuple[float, float, float, float] = (1.0, 0.80, 1.20, 1.15),
    kiai_sr_boost: float = 0.8,
    kiai_density_boost: float = 0.70,
    kiai_smooth_steps: int = 64,
    kiai_min_steps: int = 64,
    kiai_min_gap_steps: int = 48,
    kiai_chordjack_bias: float = 0.75,
    phrase_steps: int = 32,
    phrase_similarity: float = 0.90,
    phrase_preserve_prob: float = 0.85,
    phrase_tail_keep_steps: int = 8,
    title: str = "AI Jack 4K",
    artist: str = "Unknown",
    version: str = "AI Jack",
    seed: int | None = None,
) -> GenerationResult:
    """Runs Model 1 -> Model 2 -> Phrase Variation -> Snap -> Playability Check."""
    device = next(model1.parameters()).device
    if seed is not None:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
    n_steps = spec_grid.shape[-1]

    # Analyze structure & Kiai on original normalized spectrogram across all 4 stems
    energy_env = compute_energy_envelope(spec_grid, smooth_steps=kiai_smooth_steps)
    is_kiai = detect_kiai_sections(
        energy_env,
        enter_thresh=0.62,
        exit_thresh=0.48,
        min_kiai_steps=kiai_min_steps,
        min_gap_steps=kiai_min_gap_steps,
    )
    kiai_ratio = float(np.mean(is_kiai)) if len(is_kiai) else 0.0

    # Re-balance stem channels at inference so vocals/melody (other) aren't drowned by bass
    bal = np.array(stem_balance[: spec_grid.shape[0]], dtype=np.float32)[:, None, None]
    spec_balanced = spec_grid.astype(np.float32) * bal

    effective_sr = np.clip(
        star_rating + kiai_sr_boost * (energy_env - 0.5) * 2.0,
        5.5,
        9.5,
    ).astype(np.float32)

    cond1 = np.zeros((n_steps, 3), dtype=np.float32)
    cond1[:, 0] = effective_sr / 10.0
    cond1[:, 1] = bpm / 200.0
    cond1[:, 2] = step_dt_ms.astype(np.float32) / 150.0

    spec_t = torch.from_numpy(spec_balanced).unsqueeze(0).to(device)
    cond1_t = torch.from_numpy(cond1).unsqueeze(0).to(device)
    logits1 = model1(spec_t, cond1_t)[0].cpu().numpy()

    on_mask, pred_density = _predict_onset_and_density(
        logits1,
        onset_threshold=onset_threshold,
        energy_env=energy_env,
        is_kiai=is_kiai,
        kiai_density_boost=kiai_density_boost,
    )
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
            copied_phrases=0,
            kiai_ratio=kiai_ratio,
        )

    dummy_labels = np.zeros(n_steps, dtype=np.uint8)
    ev = extract_note_events_from_grid(
        spec_grid=spec_balanced,
        grid_times_ms=grid_times_ms,
        labels_4bit=dummy_labels,
        density=pred_density,
        star_rating=star_rating,
        bpm=bpm,
        jack_note_ratio=jack_ratio_target,
        audio_window=audio_window,
        event_indices=onset_indices,
    )
    ev["cond"][:, 0] = effective_sr[onset_indices] / 10.0
    ev_kiai = is_kiai[onset_indices]
    ev["cond"][ev_kiai, 2] = np.clip(jack_ratio_target + 0.18, 0.0, 0.92)
    cj_bias = np.where(ev_kiai, float(kiai_chordjack_bias), 0.0).astype(np.float32)

    states_4bit, _ = model2.generate(
        audio_win=torch.from_numpy(ev["audio_win"]).to(device),
        density=torch.from_numpy(ev["density"]).to(device),
        delta_t=torch.from_numpy(ev["delta_t"]).to(device),
        cond=torch.from_numpy(ev["cond"]).to(device),
        temperature=temperature,
        top_k=top_k,
        chordjack_bias=cj_bias,
    )

    # Project states onto grid so repeated musical phrases can be varied organically
    state_grid = np.zeros(n_steps, dtype=np.int64)
    state_grid[onset_indices] = states_4bit
    copied_phrases = 0
    if phrase_steps > 0 and phrase_similarity < 1.0:
        state_grid, copied_phrases = apply_phrase_consistency(
            state_grid=state_grid,
            spec_grid=spec_grid,
            phrase_steps=phrase_steps,
            similarity_threshold=phrase_similarity,
            preserve_prob=phrase_preserve_prob,
            tail_keep_steps=phrase_tail_keep_steps,
            seed=seed,
        )

    active_indices = np.flatnonzero(state_grid > 0)
    ev_pairs: list[tuple[int, int]] = []
    seen_t: set[int] = set()
    for step_idx in active_indices:
        t_snap = snap_times_to_grid(
            [float(grid_times_ms[step_idx])],
            bpm=bpm,
            offset_ms=offset_ms,
            divisors=snap_divisors,
        )[0]
        if t_snap in seen_t:
            continue
        seen_t.add(t_snap)
        ev_pairs.append((t_snap, int(state_grid[step_idx])))

    play_report = enforce_playability(
        events=ev_pairs,
        state_probs=None,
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
    bm.timing_points.extend(_build_kiai_timing_points(grid_times_ms, is_kiai))
    bm.timing_points.sort(key=lambda tp: (tp.time, 0 if tp.uninherited else 1))

    jm = compute_jack_metrics(bm, JackFilterConfig(min_notes=1, min_jack_density=0.0))
    return GenerationResult(
        beatmap=bm,
        playability=play_report,
        jack_metrics=jm,
        raw_onset_count=len(onset_indices),
        copied_phrases=copied_phrases,
        kiai_ratio=kiai_ratio,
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
    sr_range: tuple[float, float] = (6.0, 8.2),
    jack_range: tuple[float, float] = (0.40, 0.85),
    temp_range: tuple[float, float] = (0.45, 0.70),
    onset_threshold: float | None = 0.42,
    top_k: int = 3,
    snap_divisors: tuple[int, ...] = (4, 8, 12),
    playability_cfg: PlayabilityConfig | None = None,
    stem_balance: tuple[float, float, float, float] = (1.0, 0.80, 1.20, 1.15),
    kiai_sr_boost: float = 0.8,
    kiai_density_boost: float = 0.70,
    kiai_smooth_steps: int = 64,
    kiai_min_steps: int = 64,
    kiai_min_gap_steps: int = 48,
    kiai_chordjack_bias: float = 0.75,
    phrase_steps: int = 32,
    phrase_similarity: float = 0.90,
    phrase_preserve_prob: float = 0.85,
    phrase_tail_keep_steps: int = 8,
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
            stem_balance=stem_balance,
            kiai_sr_boost=kiai_sr_boost,
            kiai_density_boost=kiai_density_boost,
            kiai_smooth_steps=kiai_smooth_steps,
            kiai_min_steps=kiai_min_steps,
            kiai_min_gap_steps=kiai_min_gap_steps,
            kiai_chordjack_bias=kiai_chordjack_bias,
            phrase_steps=phrase_steps,
            phrase_similarity=phrase_similarity,
            phrase_preserve_prob=phrase_preserve_prob,
            phrase_tail_keep_steps=phrase_tail_keep_steps,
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
                "copied_phrases": res.copied_phrases,
                "kiai_ratio": round(res.kiai_ratio, 3),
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
