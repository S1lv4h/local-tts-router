"""Pluggable TTS backends.

Each backend wraps an open-source model behind one common interface, so the
router can treat them uniformly and pick the best output per line. Backends
that aren't installed (or aren't configured) report ``available() == False``
and are simply skipped, so the demo runs with whatever you have.
"""
from __future__ import annotations
import abc


class TTSBackend(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def synth(self, text: str, out_path: str, lang: str = "en", seed: int | None = None) -> None:
        """Synthesize ``text`` to a mono wav at ``out_path``."""

    def available(self) -> bool:
        return True

    def supports(self, lang: str) -> bool:
        return True


class MMSBackend(TTSBackend):
    """Meta MMS-TTS via HuggingFace transformers.

    ~1,100 languages, no reference audio needed. Uses ISO 639-3 codes
    (eng, spa, fra, deu ...). Good for the multilingual coverage story.
    """
    name = "mms"

    def __init__(self, device: str | None = None):
        self.device = device
        self._cache: dict = {}

    def available(self) -> bool:
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401
            return True
        except Exception:
            return False

    def _model(self, lang: str):
        if lang not in self._cache:
            import torch
            from transformers import VitsModel, AutoTokenizer
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model_id = f"facebook/mms-tts-{lang}"
            model = VitsModel.from_pretrained(model_id).to(dev).eval()
            tok = AutoTokenizer.from_pretrained(model_id)
            self._cache[lang] = (model, tok, dev)
        return self._cache[lang]

    def synth(self, text, out_path, lang="eng", seed=None):
        import torch
        import soundfile as sf
        if seed is not None:
            torch.manual_seed(seed)  # VITS is stochastic; seeds give distinct candidates
        model, tok, dev = self._model(lang)
        inputs = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            wav = model(**inputs).waveform[0].cpu().numpy()
        sf.write(out_path, wav, model.config.sampling_rate)


class PiperBackend(TTSBackend):
    """Piper: fast, fully offline, single-speaker neural voices.

    Point it at a downloaded ``.onnx`` voice model. Requires the ``piper`` CLI
    on PATH (``pip install piper-tts``).
    """
    name = "piper"

    def __init__(self, voice_onnx: str):
        self.voice = voice_onnx

    def available(self) -> bool:
        import os
        import shutil
        return shutil.which("piper") is not None and os.path.exists(self.voice)

    def synth(self, text, out_path, lang="en", seed=None):
        import subprocess
        subprocess.run(
            ["piper", "--model", self.voice, "--output_file", out_path],
            input=text.encode("utf-8"), check=True,
        )


class XTTSCloneBackend(TTSBackend):
    """Coqui XTTS v2: zero-shot voice cloning.

    Needs a short reference wav of the target speaker. Provide your OWN
    consented sample, do not commit third-party or community voices.
    """
    name = "xtts-clone"

    def __init__(self, speaker_wav: str, device: str | None = None,
                 model: str = "tts_models/multilingual/multi-dataset/xtts_v2"):
        self.speaker_wav = speaker_wav
        self.device = device
        self.model_name = model
        self._tts = None

    def available(self) -> bool:
        import os
        try:
            import TTS  # noqa: F401
            return os.path.exists(self.speaker_wav)
        except Exception:
            return False

    def _load(self):
        if self._tts is None:
            import torch
            from TTS.api import TTS
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tts = TTS(self.model_name).to(dev)
        return self._tts

    def synth(self, text, out_path, lang="en", seed=None):
        tts = self._load()
        tts.tts_to_file(text=text, file_path=out_path,
                        language=lang, speaker_wav=self.speaker_wav)


class CoquiBackend(TTSBackend):
    """Coqui TTS single-speaker model (no reference audio, no license prompt).

    Language-specific, so it only enters the race for its own language.
    """
    name = "coqui"

    def __init__(self, model: str = "tts_models/en/ljspeech/vits",
                 lang: str = "en", device: str | None = None):
        self.model_name = model
        self.lang = lang
        self.device = device
        self._tts = None

    def available(self) -> bool:
        try:
            import TTS  # noqa: F401
            return True
        except Exception:
            return False

    def supports(self, lang: str) -> bool:
        return lang == self.lang

    def _load(self):
        if self._tts is None:
            import torch
            from TTS.api import TTS
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tts = TTS(self.model_name).to(dev)
        return self._tts

    def synth(self, text, out_path, lang="en", seed=None):
        self._load().tts_to_file(text=text, file_path=out_path)
