"""4-stem audio separation wrapper using Demucs (htdemucs)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

STEM_ORDER = ("drums", "bass", "vocals", "other")


class DemucsSeparator:
    """Lazy-loading wrapper around Demucs htdemucs for 4-channel stem separation."""

    def __init__(
        self,
        model_name: str = "htdemucs",
        device: str = "cuda",
        shifts: int = 1,
        overlap: float = 0.25,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.shifts = shifts
        self.overlap = overlap
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from demucs.pretrained import get_model
        except ImportError as exc:
            raise ImportError(
                "Demucs/PyTorch is required for audio separation. "
                "Install extras with: pip install -e '.[audio]'"
            ) from exc

        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"

        model = get_model(self.model_name)
        model.eval()
        model.to(self.device)
        self._model = model

    @property
    def sample_rate(self) -> int:
        self._ensure_loaded()
        return int(self._model.samplerate)

    def separate_file(self, audio_path: Path) -> tuple[torch.Tensor, int]:
        """Separates an audio file into a tensor of shape (4, channels, samples).

        Stem order matches STEM_ORDER: (drums, bass, vocals, other).
        """
        import soundfile as sf
        import torch
        import torchaudio
        from demucs.apply import apply_model

        self._ensure_loaded()
        assert self._model is not None

        try:
            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            # sf.read returns (samples, channels) -> transpose to (channels, samples)
            wav = torch.from_numpy(data.T.copy())
        except (sf.LibsndfileError, RuntimeError, OSError):
            import librosa

            y, sr = librosa.load(str(audio_path), sr=None, mono=False)
            wav_np = y[None, :] if y.ndim == 1 else y
            wav = torch.from_numpy(wav_np.astype("float32", copy=False))
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2]

        target_sr = int(self._model.samplerate)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)

        # Normalize per Demucs convention before apply_model
        ref = wav.mean(0)
        mean = ref.mean()
        std = ref.std().clamp_min(1e-6)
        wav_norm = (wav - mean) / std

        with torch.no_grad():
            sources = apply_model(
                self._model,
                wav_norm.unsqueeze(0).to(self.device),
                shifts=self.shifts,
                split=True,
                overlap=self.overlap,
                progress=False,
            )[0]
            sources = sources * std + mean

        # Reorder stems explicitly to STEM_ORDER
        source_names = list(self._model.sources)
        order_idx = [source_names.index(name) for name in STEM_ORDER]
        ordered = sources[order_idx].cpu()
        if str(self.device).startswith("cuda"):
            torch.cuda.empty_cache()
        return ordered, target_sr
