"""local-tts-router: local, multi-model TTS with automated round-trip quality gating."""
from .router import TTSRouter, Candidate
from .judge import WhisperJudge, char_error_rate
from .backends import TTSBackend, MMSBackend, PiperBackend, XTTSCloneBackend, CoquiBackend

__all__ = [
    "TTSRouter", "Candidate", "WhisperJudge", "char_error_rate",
    "TTSBackend", "MMSBackend", "PiperBackend", "XTTSCloneBackend", "CoquiBackend",
]
