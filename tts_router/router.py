"""Multi-model TTS router with best-of-N selection.

For each line, generate candidates across every available backend (and
optionally multiple seeds per backend), score each candidate with the
round-trip judge, and keep the best. This is the "route to the engine that
actually sounds right, per line, automatically" pattern, the same idea an
on-device product uses to pick between a fast local model and a heavier one.
"""
from __future__ import annotations
import dataclasses
import os
import tempfile


# Whisper judge uses 2-letter codes; MMS-TTS uses ISO 639-3. Map as needed.
_MMS = {"en": "eng", "es": "spa", "fr": "fra", "de": "deu", "it": "ita",
        "pt": "por", "nl": "nld", "pl": "pol", "ru": "rus"}


def _backend_lang(backend, lang: str) -> str:
    if backend.name == "mms":
        return _MMS.get(lang, lang)
    return lang


@dataclasses.dataclass
class Candidate:
    backend: str
    seed: int
    wav_path: str
    cer: float


class TTSRouter:
    def __init__(self, backends, judge, n_per_backend: int = 1):
        self.backends = [b for b in backends if b.available()]
        self.judge = judge
        self.n = n_per_backend
        if not self.backends:
            raise RuntimeError(
                "No TTS backends available. Install at least one (see README)."
            )

    def synth_best(self, text: str, lang: str = "en", out_dir: str | None = None):
        out_dir = out_dir or tempfile.mkdtemp()
        os.makedirs(out_dir, exist_ok=True)
        cands: list[Candidate] = []
        applicable = [b for b in self.backends if b.supports(lang)]
        for b in applicable:
            for s in range(self.n):
                wav = os.path.join(out_dir, f"{b.name}_seed{s}.wav")
                try:
                    b.synth(text, wav, lang=_backend_lang(b, lang), seed=s)
                except Exception as e:  # a failed backend just drops out of the race
                    print(f"  [skip] {b.name} seed{s}: {str(e)[:90]}")
                    continue
                score = self.judge.score(wav, text, lang=lang)
                cands.append(Candidate(b.name, s, wav, score))
        if not cands:
            raise RuntimeError("All backends failed for this line.")
        cands.sort(key=lambda c: c.cer)
        return cands[0], cands
