"""Language-agnostic quality judge.

Synthesize -> transcribe with Whisper -> character error rate against the
reference text. Lower is better. This is how you validate TTS quality across
many languages you don't personally speak: an objective, automatic gate you
can run on every model and every change.
"""
from __future__ import annotations
import re
import unicodedata


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s]", "", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def char_error_rate(ref: str, hyp: str) -> float:
    """Character error rate (Levenshtein distance / reference length)."""
    ref, hyp = _norm(ref), _norm(hyp)
    m, n = len(ref), len(hyp)
    if m == 0:
        return 0.0 if n == 0 else 1.0
    d = list(range(n + 1))
    for i in range(1, m + 1):
        prev, d[0] = d[0], i
        for j in range(1, n + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return d[n] / m


class WhisperJudge:
    """Transcribes synthesized audio and scores it against the target text."""

    def __init__(self, model_size: str = "base", device: str | None = None):
        import whisper
        self.model = whisper.load_model(model_size, device=device)

    def score(self, wav_path: str, ref_text: str, lang: str | None = None) -> float:
        kwargs = {"fp16": False}
        if lang:
            kwargs["language"] = lang
        hyp = self.model.transcribe(wav_path, **kwargs)["text"]
        return char_error_rate(ref_text, hyp)
