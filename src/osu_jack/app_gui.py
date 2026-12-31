"""Desktop GUI application (Windows/Cross-platform) for 4K Jack beatmap generation."""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import yaml

from osu_jack.audio.beat_tracker import DEFAULT_TIMING_ANLYZ_EXE, estimate_bpm_and_offset
from osu_jack.osu_io.lazer import sanitize_filename
from osu_jack.osu_io.writer import list_osz_difficulties

APP_STATE_PATH = Path("outputs/.app_state.json")
AUDIO_FILETYPES = [
    ("Audio files", "*.mp3 *.ogg *.wav *.flac *.m4a *.opus"),
    ("All files", "*.*"),
]


@dataclass(slots=True)
class RuntimeCapabilities:
    """Detected local inference capabilities (Torch/CUDA and TimingAnlyz)."""

    torch_ready: bool
    audio_deps_ready: bool
    device: str
    gpu_name: str
    timing_anlyz_ready: bool
    missing_reason: str = ""


def detect_runtime_capabilities(timing_exe: Path = DEFAULT_TIMING_ANLYZ_EXE) -> RuntimeCapabilities:
    """Inspects local Python packages, CUDA GPU, and TimingAnlyz/BASS.dll availability."""
    timing_ready = (
        sys.platform == "win32"
        and timing_exe.exists()
        and (timing_exe.parent / "BASS.dll").exists()
    )
    try:
        import torch
    except ImportError as exc:
        return RuntimeCapabilities(
            torch_ready=False,
            audio_deps_ready=False,
            device="cpu",
            gpu_name="",
            timing_anlyz_ready=timing_ready,
            missing_reason=f"Chưa cài PyTorch ({exc})",
        )

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else ""
    device = "cuda" if cuda_ok else "cpu"

    missing_audio: list[str] = []
    for pkg in ("torchaudio", "demucs", "librosa", "soundfile"):
        try:
            __import__(pkg)
        except ImportError:
            missing_audio.append(pkg)

    return RuntimeCapabilities(
        torch_ready=True,
        audio_deps_ready=not missing_audio,
        device=device,
        gpu_name=gpu_name,
        timing_anlyz_ready=timing_ready,
        missing_reason=(
            f"Thiếu thư viện audio: {', '.join(missing_audio)}" if missing_audio else ""
        ),
    )


def find_default_checkpoint(candidates: tuple[str, ...]) -> str:
    """Returns the first existing checkpoint path among common local locations."""
    for rel in candidates:
        p = Path(rel)
        if p.exists():
            return str(p)
    return candidates[0]


def load_app_state(state_path: Path = APP_STATE_PATH) -> dict[str, Any]:
    """Loads persisted GUI form values if present."""
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_app_state(payload: dict[str, Any], state_path: Path = APP_STATE_PATH) -> None:
    """Saves GUI form values under outputs/ without polluting git."""
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


class JackMapperApp(tk.Tk):
    """Tkinter desktop app wrapping Demucs + Model 1 + Model 2 + Playability."""

    def __init__(self, project_root: Path | None = None) -> None:
        super().__init__()
        self.project_root = (project_root or Path.cwd()).resolve()
        os.chdir(self.project_root)

        self.title("osu!mania 4K Jack AI Mapper (Local)")
        self.geometry("860x760")
        self.minsize(780, 680)

        self._msg_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._worker_busy = False
        self._last_generated_osz: Path | None = None

        # Session caches to speed up repeated generations on the same song/checkpoints
        self._loaded_m1_key: str | None = None
        self._loaded_m1: Any = None
        self._loaded_m2_key: str | None = None
        self._loaded_m2: Any = None
        self._audio_window: int = 3
        self._separator: Any = None
        self._active_audio_key: str | None = None
        self._stems_cache_key: str | None = None
        self._stems_cache: Any = None

        self.caps = detect_runtime_capabilities()
        self._init_vars()
        self._build_ui()
        self._restore_state()
        self._refresh_status_banner()
        self.after(100, self._poll_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_vars(self) -> None:
        m1_def = find_default_checkpoint(
            (
                "checkpoints/exp_reg_aug/best_onset.pt",
                "checkpoints/model1/best_onset.pt",
                "checkpoints/best_onset.pt",
            )
        )
        m2_def = find_default_checkpoint(
            (
                "checkpoints/model2_m2_default/best_pattern.pt",
                "checkpoints/model2/best_pattern.pt",
                "checkpoints/best_pattern.pt",
            )
        )
        self.var_m1 = tk.StringVar(value=m1_def)
        self.var_m2 = tk.StringVar(value=m2_def)
        self.var_audio = tk.StringVar(value="")
        self.var_title = tk.StringVar(value="")
        self.var_artist = tk.StringVar(value="AI Generated")
        self.var_auto_timing = tk.BooleanVar(value=True)
        self.var_bpm = tk.StringVar(value="")
        self.var_offset = tk.StringVar(value="")
        self.var_sr = tk.DoubleVar(value=6.5)
        self.var_jack = tk.DoubleVar(value=0.55)
        self.var_temp = tk.DoubleVar(value=0.55)
        self.var_onset = tk.DoubleVar(value=0.42)
        self.var_seed = tk.StringVar(value="")
        self.var_diff_name = tk.StringVar(value="")
        self.var_merge_same_song = tk.BooleanVar(value=True)
        self.var_out_osz = tk.StringVar(value="")
        self.var_osz_diffs = tk.StringVar(value="Diff trong .osz: (chưa tạo)")
        self.var_status = tk.StringVar(value="Sẵn sàng.")
        self.var_env_banner = tk.StringVar(value="")

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        # Header + environment badge
        header = ttk.Frame(outer)
        header.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(
            header,
            text="osu!mania 4K Jack AI Beatmap Generator",
            font=("Segoe UI", 14, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Label(header, textvariable=self.var_env_banner, foreground="#1f6feb").pack(
            side=tk.RIGHT
        )

        # 1. Checkpoints
        ckpt_box = ttk.LabelFrame(outer, text="1. Model Checkpoints (.pt)", padding=10)
        ckpt_box.pack(fill=tk.X, pady=4)
        ckpt_box.columnconfigure(1, weight=1)
        self._add_path_row(ckpt_box, 0, "Model 1 (Onset):", self.var_m1, self._browse_m1)
        self._add_path_row(ckpt_box, 1, "Model 2 (Pattern):", self.var_m2, self._browse_m2)

        # 2. Audio & Timing
        audio_box = ttk.LabelFrame(outer, text="2. Nhạc đầu vào & Timing (BPM / Offset)", padding=10)
        audio_box.pack(fill=tk.X, pady=4)
        audio_box.columnconfigure(1, weight=1)
        audio_box.columnconfigure(3, weight=1)

        self._add_path_row(
            audio_box, 0, "File nhạc:", self.var_audio, self._browse_audio, colspan=3
        )

        ttk.Label(audio_box, text="Tên bài (Title):").grid(row=1, column=0, sticky=tk.W, pady=3)
        ttk.Entry(audio_box, textvariable=self.var_title).grid(
            row=1, column=1, sticky=tk.EW, padx=(6, 12), pady=3
        )
        ttk.Label(audio_box, text="Nghệ sĩ (Artist):").grid(row=1, column=2, sticky=tk.W, pady=3)
        ttk.Entry(audio_box, textvariable=self.var_artist).grid(
            row=1, column=3, sticky=tk.EW, padx=(6, 0), pady=3
        )

        timing_row = ttk.Frame(audio_box)
        timing_row.grid(row=2, column=0, columnspan=4, sticky=tk.EW, pady=(6, 0))
        ttk.Checkbutton(
            timing_row,
            text="Tự động dò BPM & Offset nếu để trống",
            variable=self.var_auto_timing,
        ).pack(side=tk.LEFT)
        ttk.Label(timing_row, text="BPM:").pack(side=tk.LEFT, padx=(16, 4))
        ttk.Entry(timing_row, textvariable=self.var_bpm, width=10).pack(side=tk.LEFT)
        ttk.Label(timing_row, text="Offset (ms):").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Entry(timing_row, textvariable=self.var_offset, width=10).pack(side=tk.LEFT)
        self.btn_detect = ttk.Button(
            timing_row, text="Dò thử BPM/Offset", command=self._on_detect_timing
        )
        self.btn_detect.pack(side=tk.RIGHT)

        # 3. Generation Parameters
        cfg_box = ttk.LabelFrame(outer, text="3. Độ khó, Phong cách Jack & Xuất file", padding=10)
        cfg_box.pack(fill=tk.X, pady=4)
        cfg_box.columnconfigure(1, weight=1)
        cfg_box.columnconfigure(3, weight=1)

        self._add_scale_row(cfg_box, 0, 0, "Star Rating:", self.var_sr, 5.5, 9.0, 0.1)
        self._add_scale_row(cfg_box, 0, 2, "Jack Ratio:", self.var_jack, 0.30, 0.90, 0.05)
        self._add_scale_row(cfg_box, 1, 0, "Temperature:", self.var_temp, 0.25, 0.95, 0.05)
        self._add_scale_row(cfg_box, 1, 2, "Onset Thresh:", self.var_onset, 0.25, 0.65, 0.02)

        ttk.Label(cfg_box, text="Tên diff (tuỳ chọn):").grid(row=2, column=0, sticky=tk.W, pady=4)
        ttk.Entry(cfg_box, textvariable=self.var_diff_name).grid(
            row=2, column=1, sticky=tk.EW, padx=(6, 12), pady=4
        )
        ttk.Label(cfg_box, text="Seed (tuỳ chọn):").grid(row=2, column=2, sticky=tk.W, pady=4)
        ttk.Entry(cfg_box, textvariable=self.var_seed, width=14).grid(
            row=2, column=3, sticky=tk.W, padx=(6, 0), pady=4
        )

        ttk.Label(cfg_box, text="File xuất (.osz):").grid(row=3, column=0, sticky=tk.W, pady=4)
        ttk.Entry(cfg_box, textvariable=self.var_out_osz).grid(
            row=3, column=1, columnspan=2, sticky=tk.EW, padx=(6, 6), pady=4
        )
        out_btns = ttk.Frame(cfg_box)
        out_btns.grid(row=3, column=3, sticky=tk.E, pady=4)
        ttk.Button(out_btns, text="Lưu thành...", command=self._browse_out_osz).pack(side=tk.LEFT)
        ttk.Button(out_btns, text="Làm mới", command=self._on_reset_osz).pack(
            side=tk.LEFT, padx=(4, 0)
        )

        merge_row = ttk.Frame(cfg_box)
        merge_row.grid(row=4, column=0, columnspan=4, sticky=tk.EW, pady=(2, 0))
        ttk.Checkbutton(
            merge_row,
            text="Gộp nhiều diff cùng bài vào chung 1 file .osz (dễ so sánh & tránh trùng bài)",
            variable=self.var_merge_same_song,
            command=self._on_toggle_merge,
        ).pack(side=tk.LEFT)
        ttk.Label(cfg_box, textvariable=self.var_osz_diffs, foreground="#444d56").grid(
            row=5, column=0, columnspan=4, sticky=tk.W, pady=(4, 0)
        )

        # 4. Actions & Progress
        act_row = ttk.Frame(outer)
        act_row.pack(fill=tk.X, pady=(8, 4))
        self.btn_generate = ttk.Button(
            act_row, text="Tạo Beatmap (.osz)", command=self._on_generate
        )
        self.btn_generate.pack(side=tk.LEFT)
        self.btn_open_osu = ttk.Button(
            act_row,
            text="Mở thẳng trong osu!lazer",
            command=self._on_open_osz,
            state=tk.DISABLED,
        )
        self.btn_open_osu.pack(side=tk.LEFT, padx=8)
        ttk.Button(act_row, text="Mở thư mục outputs", command=self._on_open_outputs).pack(
            side=tk.LEFT
        )
        self.progress = ttk.Progressbar(act_row, mode="indeterminate", length=180)
        self.progress.pack(side=tk.RIGHT)
        ttk.Label(act_row, textvariable=self.var_status).pack(side=tk.RIGHT, padx=10)

        # 5. Live Log & Result Summary
        log_box = ttk.LabelFrame(outer, text="Nhật ký xử lý & Chỉ số Beatmap", padding=8)
        log_box.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.log_text = tk.Text(
            log_box, height=13, wrap=tk.WORD, state=tk.DISABLED, font=("Consolas", 9)
        )
        scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _add_path_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        var: tk.StringVar,
        cmd: Any,
        colspan: int = 1,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=3)
        ttk.Entry(parent, textvariable=var).grid(
            row=row, column=1, columnspan=colspan, sticky=tk.EW, padx=6, pady=3
        )
        ttk.Button(parent, text="Chọn...", command=cmd).grid(
            row=row, column=1 + colspan, sticky=tk.E, pady=3
        )

    def _add_scale_row(
        self,
        parent: ttk.Frame,
        row: int,
        col: int,
        label: str,
        var: tk.DoubleVar,
        vmin: float,
        vmax: float,
        step: float,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky=tk.W, pady=3)
        cell = ttk.Frame(parent)
        cell.grid(row=row, column=col + 1, sticky=tk.EW, padx=(6, 12), pady=3)
        val_lbl = ttk.Label(cell, text=f"{var.get():.2f}", width=5)
        val_lbl.pack(side=tk.RIGHT)

        def _on_move(raw: str) -> None:
            snapped = round(float(raw) / step) * step
            var.set(round(snapped, 2))
            val_lbl.configure(text=f"{var.get():.2f}")

        scale = ttk.Scale(cell, from_=vmin, to=vmax, variable=var, command=_on_move)
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

    def _refresh_status_banner(self) -> None:
        if not self.caps.torch_ready or not self.caps.audio_deps_ready:
            hw = f"Chưa đủ thư viện ({self.caps.missing_reason})"
        elif self.caps.device == "cuda":
            hw = f"GPU: {self.caps.gpu_name}"
        else:
            hw = "Thiết bị: CPU"
        timing = "TimingAnlyz OK" if self.caps.timing_anlyz_ready else "Timing: librosa"
        self.var_env_banner.set(f"{hw} | {timing}")
        if not (self.caps.torch_ready and self.caps.audio_deps_ready):
            self._append_log(
                "[!] Chưa cài đủ gói PyTorch/Demucs/Librosa trong .venv.\n"
                "    Hãy chạy file setup_windows.bat để cài đặt tự động rồi mở lại app.\n"
            )

    def _append_log(self, msg: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg if msg.endswith("\n") else msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _set_busy(self, busy: bool, status_text: str) -> None:
        self._worker_busy = busy
        self.var_status.set(status_text)
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_generate.configure(state=state)
        self.btn_detect.configure(state=state)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()

    def _browse_m1(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn checkpoint Model 1 (best_onset.pt)",
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if path:
            self.var_m1.set(path)

    def _browse_m2(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn checkpoint Model 2 (best_pattern.pt)",
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if path:
            self.var_m2.set(path)

    def _browse_audio(self) -> None:
        path = filedialog.askopenfilename(title="Chọn file nhạc", filetypes=AUDIO_FILETYPES)
        if not path:
            return
        self.select_audio_file(Path(path))

    def select_audio_file(self, audio_path: Path) -> None:
        """Selects an audio file and clears song-specific timing/title/cache if changed."""
        resolved = str(audio_path.resolve())
        self.var_audio.set(str(audio_path))
        if resolved != self._active_audio_key:
            self._active_audio_key = resolved
            self.var_title.set(audio_path.stem)
            self.var_bpm.set("")
            self.var_offset.set("")
            self.var_diff_name.set("")
            self._stems_cache_key = None
            self._stems_cache = None
            self._last_generated_osz = None
            self.btn_open_osu.configure(state=tk.DISABLED)
        self._update_default_out_osz(audio_path)

    def _update_default_out_osz(self, audio_path: Path) -> None:
        safe = sanitize_filename(audio_path.stem) or "generated"
        if self.var_merge_same_song.get():
            out_path = Path("outputs") / f"{safe}_AI_Jack.osz"
        else:
            out_path = Path("outputs") / f"{safe}_AI_Jack_SR{self.var_sr.get():.1f}.osz"
        self.var_out_osz.set(str(out_path))
        self._refresh_osz_diff_preview(out_path)

    def _refresh_osz_diff_preview(self, osz_path: Path | None = None) -> None:
        raw = str(osz_path) if osz_path is not None else self.var_out_osz.get().strip()
        if not raw:
            self.var_osz_diffs.set("Diff trong .osz: (chưa chọn file)")
            return
        p = Path(raw)
        diffs = list_osz_difficulties(p)
        if diffs:
            self._last_generated_osz = p
            self.btn_open_osu.configure(state=tk.NORMAL)
            shown = ", ".join(diffs[:6]) + (f" (+{len(diffs) - 6})" if len(diffs) > 6 else "")
            self.var_osz_diffs.set(f"Diff hiện có trong .osz ({len(diffs)}): {shown}")
        elif p.exists():
            self.var_osz_diffs.set("File .osz hiện tại không đọc được diff nào.")
        else:
            self.var_osz_diffs.set("Diff hiện có trong .osz (0): sẽ tạo mới khi bấm Tạo Beatmap.")

    def _on_toggle_merge(self) -> None:
        audio_raw = self.var_audio.get().strip()
        if audio_raw:
            self._update_default_out_osz(Path(audio_raw))

    def _on_reset_osz(self) -> None:
        raw = self.var_out_osz.get().strip()
        if not raw:
            return
        p = Path(raw)
        if not p.exists():
            messagebox.showinfo("Thông báo", "Chưa có file .osz cũ để xóa.")
            return
        if messagebox.askyesno("Xác nhận làm mới", f"Xóa file .osz hiện tại để tạo bộ diff mới?\n{p}"):
            p.unlink(missing_ok=True)
            self._refresh_osz_diff_preview(p)
            self.btn_open_osu.configure(state=tk.DISABLED)
            self._append_log(f"[Reset] Đã xóa file .osz cũ: {p}")

    def _browse_out_osz(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Lưu beatmap .osz",
            defaultextension=".osz",
            filetypes=[("osu! beatmap package", "*.osz")],
            initialdir=str(Path("outputs").resolve()),
        )
        if path:
            self.var_out_osz.set(path)
            self._refresh_osz_diff_preview(Path(path))

    def _parse_optional_float(self, raw: str, label: str) -> float | None:
        txt = raw.strip()
        if not txt:
            return None
        try:
            return float(txt)
        except ValueError as exc:
            raise ValueError(f"{label} phải là số hợp lệ (nhận được '{txt}').") from exc

    def _on_detect_timing(self) -> None:
        if self._worker_busy:
            return
        audio_raw = self.var_audio.get().strip()
        if not audio_raw or not Path(audio_raw).exists():
            messagebox.showwarning("Thiếu file nhạc", "Vui lòng chọn file nhạc hợp lệ trước.")
            return
        self.select_audio_file(Path(audio_raw))

        # Always force a fresh BPM/Offset scan from the current audio file
        self._set_busy(True, "Đang dò BPM & Offset...")
        self._append_log(f"[Timing] Đang phân tích {Path(audio_raw).name}...")

        def _worker() -> None:
            try:
                bpm, off = estimate_bpm_and_offset(
                    Path(audio_raw),
                    manual_bpm=None,
                    manual_offset_ms=None,
                    use_timing_anlyz=True,
                )
                self._msg_queue.put(("timing_ok", (bpm, off)))
            except Exception as exc:  # noqa: BLE001
                self._msg_queue.put(("error", f"Lỗi dò BPM/Offset: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_generate(self) -> None:
        if self._worker_busy:
            return
        if not (self.caps.torch_ready and self.caps.audio_deps_ready):
            messagebox.showerror(
                "Thiếu thư viện AI",
                f"{self.caps.missing_reason}\n\nHãy chạy setup_windows.bat để cài đặt PyTorch & Demucs.",
            )
            return

        m1_path = Path(self.var_m1.get().strip())
        m2_path = Path(self.var_m2.get().strip())
        audio_path = Path(self.var_audio.get().strip())

        if not m1_path.is_file():
            messagebox.showerror("Thiếu Model 1", f"Không tìm thấy checkpoint Model 1:\n{m1_path}")
            return
        if not m2_path.is_file():
            messagebox.showerror("Thiếu Model 2", f"Không tìm thấy checkpoint Model 2:\n{m2_path}")
            return
        if not audio_path.is_file():
            messagebox.showerror("Thiếu file nhạc", f"Không tìm thấy file nhạc:\n{audio_path}")
            return

        try:
            manual_bpm = self._parse_optional_float(self.var_bpm.get(), "BPM")
            manual_off = self._parse_optional_float(self.var_offset.get(), "Offset (ms)")
            if manual_bpm is not None and manual_bpm <= 0:
                manual_bpm = None
            seed_txt = self.var_seed.get().strip()
            seed_val = int(seed_txt) if seed_txt else None
        except ValueError as exc:
            messagebox.showerror("Thông số không hợp lệ", str(exc))
            return

        if not self.var_auto_timing.get() and (manual_bpm is None or manual_off is None):
            messagebox.showwarning(
                "Thiếu BPM/Offset",
                "Bạn đã tắt tự động dò timing, hãy nhập đủ BPM và Offset (ms).",
            )
            return

        out_raw = self.var_out_osz.get().strip()
        if not out_raw:
            self._update_default_out_osz(audio_path)
            out_raw = self.var_out_osz.get().strip()
        out_osz = Path(out_raw)

        custom_ver = self.var_diff_name.get().strip()
        auto_ver = f"AI-Jack SR{float(self.var_sr.get()):.1f} J{round(float(self.var_jack.get()) * 100)}%"
        params = {
            "m1_path": m1_path,
            "m2_path": m2_path,
            "audio_path": audio_path,
            "title": self.var_title.get().strip() or audio_path.stem,
            "artist": self.var_artist.get().strip() or "AI Generated",
            "version": custom_ver or auto_ver,
            "merge_existing": bool(self.var_merge_same_song.get()),
            "manual_bpm": manual_bpm,
            "manual_off": manual_off,
            "sr": float(self.var_sr.get()),
            "jack": float(self.var_jack.get()),
            "temp": float(self.var_temp.get()),
            "onset": float(self.var_onset.get()),
            "seed": seed_val,
            "out_osz": out_osz,
        }

        self._save_current_state()
        self._set_busy(True, "Đang xử lý...")
        self._append_log(f"\n=== Bắt đầu tạo beatmap: {params['title']} ===")
        threading.Thread(target=self._run_generation_worker, args=(params,), daemon=True).start()

    def _run_generation_worker(self, p: dict[str, Any]) -> None:
        try:
            import torch

            from osu_jack.audio.separator import DemucsSeparator
            from osu_jack.pipeline import (
                export_generation_to_osz,
                generate_jack_beatmap,
                load_model1,
                load_model2,
                prepare_audio_grid_from_file,
            )
            from osu_jack.postprocess import PlayabilityConfig

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            audio_cfg = yaml.safe_load(Path("configs/audio.yaml").read_text(encoding="utf-8"))
            model_cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
            post_cfg = model_cfg.get("postprocess", {})
            play_cfg = PlayabilityConfig.from_dict(model_cfg)
            snap_divs = tuple(int(d) for d in post_cfg.get("snap_divisors", [4, 8, 12]))

            m1_key = str(p["m1_path"].resolve())
            m2_key = str(p["m2_path"].resolve())
            if self._loaded_m1_key != m1_key or self._loaded_m1 is None:
                self._msg_queue.put(("log", f"[1/4] Đang tải Model 1 lên {device}..."))
                self._loaded_m1 = load_model1(p["m1_path"], device)
                self._loaded_m1_key = m1_key
            if self._loaded_m2_key != m2_key or self._loaded_m2 is None:
                self._msg_queue.put(("log", f"[1/4] Đang tải Model 2 lên {device}..."))
                self._loaded_m2, self._audio_window = load_model2(p["m2_path"], device)
                self._loaded_m2_key = m2_key

            audio_key = str(p["audio_path"].resolve())
            stems_cache = self._stems_cache if self._stems_cache_key == audio_key else None
            if stems_cache is None:
                self._msg_queue.put(
                    ("log", f"[2/4] Đang dò timing & tách 4 stems Demucs trên {device}...")
                )
            else:
                self._msg_queue.put(("log", "[2/4] Dùng lại 4 stems đã tách sẵn trong bộ nhớ..."))

            if self._separator is None:
                d_cfg = audio_cfg.get("demucs", {})
                self._separator = DemucsSeparator(
                    model_name=str(d_cfg.get("model_name", "htdemucs")),
                    device=str(device),
                    shifts=int(d_cfg.get("shifts", 1)),
                    overlap=float(d_cfg.get("overlap", 0.25)),
                )

            spec_grid, grid_times_ms, step_dt_ms, bpm, offset_ms, stems_out = (
                prepare_audio_grid_from_file(
                    audio_path=p["audio_path"],
                    audio_cfg=audio_cfg,
                    device=device,
                    manual_bpm=p["manual_bpm"],
                    manual_offset_ms=p["manual_off"],
                    use_timing_anlyz=True,
                    separator=self._separator,
                    stems_cache=stems_cache,
                )
            )
            self._stems_cache_key = audio_key
            self._stems_cache = stems_out
            self._msg_queue.put(
                ("timing_filled", (bpm, offset_ms))
            )
            self._msg_queue.put(("log", f"[3/4] BPM={bpm:.3f}, Offset={offset_ms:.1f} ms. Đang sinh pattern Jack..."))

            stem_bal = tuple(float(x) for x in post_cfg.get("stem_balance", [1.0, 0.80, 1.20, 1.15]))
            res = generate_jack_beatmap(
                spec_grid=spec_grid,
                grid_times_ms=grid_times_ms,
                step_dt_ms=step_dt_ms,
                bpm=bpm,
                offset_ms=offset_ms,
                audio_filename=p["audio_path"].name,
                model1=self._loaded_m1,
                model2=self._loaded_m2,
                audio_window=self._audio_window,
                star_rating=p["sr"],
                jack_ratio_target=p["jack"],
                onset_threshold=p["onset"],
                temperature=p["temp"],
                top_k=int(post_cfg.get("top_k", 3)),
                snap_divisors=snap_divs,
                playability_cfg=play_cfg,
                stem_balance=stem_bal,
                kiai_sr_boost=float(post_cfg.get("kiai_sr_boost", 0.8)),
                kiai_density_boost=float(post_cfg.get("kiai_density_boost", 0.70)),
                kiai_smooth_steps=int(post_cfg.get("kiai_smooth_steps", 64)),
                kiai_min_steps=int(post_cfg.get("kiai_min_steps", 64)),
                kiai_min_gap_steps=int(post_cfg.get("kiai_min_gap_steps", 48)),
                kiai_chordjack_bias=float(post_cfg.get("kiai_chordjack_bias", 0.75)),
                phrase_steps=int(post_cfg.get("phrase_steps", 32)),
                phrase_similarity=float(post_cfg.get("phrase_similarity", 0.90)),
                phrase_preserve_prob=float(post_cfg.get("phrase_preserve_prob", 0.85)),
                phrase_tail_keep_steps=int(post_cfg.get("phrase_tail_keep_steps", 8)),
                title=p["title"],
                artist=p["artist"],
                version=p["version"],
                seed=p["seed"],
            )

            self._msg_queue.put(("log", f"[4/4] Đang đóng gói .osz -> {p['out_osz']}"))
            export_generation_to_osz(
                res,
                audio_path=p["audio_path"],
                out_osz=p["out_osz"],
                osu_stem=p["title"],
                merge_existing=p["merge_existing"],
            )

            all_diffs = list_osz_difficulties(p["out_osz"])
            summary = {
                "out_osz": str(p["out_osz"]),
                "diff_version": res.beatmap.metadata.get("Version", p["version"]),
                "all_diffs": all_diffs,
                "bpm": round(bpm, 3),
                "offset_ms": round(offset_ms, 2),
                "total_notes": len(res.playability.notes),
                "jack_ratio": round(res.jack_metrics.jack_note_ratio, 3),
                "kiai_ratio": round(res.kiai_ratio, 3),
                "copied_phrases": res.copied_phrases,
                "min_col_ms": round(res.playability.min_col_interval_ms, 1),
                "left_ratio": round(res.playability.final_left_ratio, 3),
                "max_anchor": res.playability.max_anchor_seen,
                "single": res.jack_metrics.single_count,
                "jump": res.jack_metrics.jump_count,
                "hand": res.jack_metrics.hand_count,
                "quad": res.jack_metrics.quad_count,
            }
            self._msg_queue.put(("gen_ok", summary))
        except Exception as exc:  # noqa: BLE001
            self._msg_queue.put(("error", f"Lỗi tạo beatmap: {exc}"))

    def _poll_queue(self) -> None:
        while not self._msg_queue.empty():
            kind, payload = self._msg_queue.get_nowait()
            if kind == "log":
                self._append_log(str(payload))
            elif kind == "timing_ok":
                bpm, off = payload
                self.var_bpm.set(f"{bpm:.3f}")
                self.var_offset.set(f"{off:.1f}")
                self._append_log(f"[Timing] Đã dò: BPM = {bpm:.3f}, Offset = {off:.1f} ms")
                self._set_busy(False, "Đã dò xong timing.")
            elif kind == "timing_filled":
                bpm, off = payload
                if not self.var_bpm.get().strip():
                    self.var_bpm.set(f"{bpm:.3f}")
                if not self.var_offset.get().strip():
                    self.var_offset.set(f"{off:.1f}")
            elif kind == "gen_ok":
                s = payload
                self._last_generated_osz = Path(s["out_osz"])
                self.btn_open_osu.configure(state=tk.NORMAL)
                self._refresh_osz_diff_preview(self._last_generated_osz)
                self._append_log(
                    f"Hoàn tất diff [{s['diff_version']}]! Tổng số diff trong .osz: {len(s['all_diffs'])}\n"
                    f"  - File: {s['out_osz']}\n"
                    f"  - Tổng notes: {s['total_notes']} | Jack: {s['jack_ratio']:.1%} | Kiai: {s['kiai_ratio']:.1%}\n"
                    f"  - Single: {s['single']}, Jump: {s['jump']}, Hand: {s['hand']}, Quad: {s['quad']}\n"
                    f"  - Min col interval: {s['min_col_ms']} ms | Left ratio: {s['left_ratio']} | Max anchor: {s['max_anchor']}\n"
                )
                self._set_busy(False, f"Đã thêm diff [{s['diff_version']}]!")
            elif kind == "error":
                self._append_log(f"[ERROR] {payload}")
                self._set_busy(False, "Có lỗi xảy ra.")
                messagebox.showerror("Lỗi", str(payload))
        self.after(100, self._poll_queue)

    def _on_open_osz(self) -> None:
        if self._last_generated_osz and self._last_generated_osz.exists():
            os.startfile(str(self._last_generated_osz.resolve()))

    def _on_open_outputs(self) -> None:
        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(out_dir.resolve()))

    def _restore_state(self) -> None:
        st = load_app_state()
        if st.get("m1") and Path(st["m1"]).exists():
            self.var_m1.set(st["m1"])
        if st.get("m2") and Path(st["m2"]).exists():
            self.var_m2.set(st["m2"])
        if "sr" in st:
            self.var_sr.set(float(st["sr"]))
        if "jack" in st:
            self.var_jack.set(float(st["jack"]))
        if "temp" in st:
            self.var_temp.set(float(st["temp"]))
        if "onset" in st:
            self.var_onset.set(float(st["onset"]))
        if "merge" in st:
            self.var_merge_same_song.set(bool(st["merge"]))

    def _save_current_state(self) -> None:
        save_app_state(
            {
                "m1": self.var_m1.get().strip(),
                "m2": self.var_m2.get().strip(),
                "sr": float(self.var_sr.get()),
                "jack": float(self.var_jack.get()),
                "temp": float(self.var_temp.get()),
                "onset": float(self.var_onset.get()),
                "merge": bool(self.var_merge_same_song.get()),
            }
        )

    def _on_close(self) -> None:
        self._save_current_state()
        self.destroy()


def launch_desktop_app(project_root: Path | None = None) -> None:
    """Starts the Tkinter desktop GUI."""
    app = JackMapperApp(project_root=project_root)
    app.mainloop()
