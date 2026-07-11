#!/usr/bin/env python3
"""Demo: route a set of lines across whatever TTS backends are installed,
pick the best per line by round-trip CER, and print a scoreboard.

    python examples/run.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tts_router.backends import MMSBackend, CoquiBackend, PiperBackend, XTTSCloneBackend  # noqa: E402,F401
from tts_router.judge import WhisperJudge  # noqa: E402
from tts_router.router import TTSRouter  # noqa: E402

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "out")


def load_lines(path):
    lines = []
    for raw in open(path, encoding="utf-8"):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        lang, text = raw.split("\t", 1)
        lines.append((lang.strip(), text.strip()))
    return lines


def main():
    backends = [MMSBackend()]  # multilingual; add more engines to the race below
    # Optional extra backends, configure and uncomment to add them to the race:
    # backends.append(CoquiBackend())                                   # English specialist
    # backends.append(PiperBackend("/path/to/voice.onnx"))              # offline single-speaker
    # backends.append(XTTSCloneBackend("/path/to/your_consented_ref.wav"))  # zero-shot cloning

    judge = WhisperJudge("base")
    router = TTSRouter(backends, judge, n_per_backend=3)  # best-of-3 candidates per line
    lines = load_lines(os.path.join(HERE, "..", "sample_lines.txt"))

    print(f"backends in the race: {[b.name for b in router.backends]}\n")
    for i, (lang, text) in enumerate(lines):
        best, cands = router.synth_best(text, lang=lang, out_dir=os.path.join(OUT, f"line{i}"))
        board = "  ".join(f"{c.backend}:{c.cer:.2f}" for c in sorted(cands, key=lambda c: c.cer))
        print(f"[{lang}] {text!r}")
        print(f"  winner: {best.backend} (CER {best.cer:.2f})   scoreboard: {board}")
        print(f"  -> {best.wav_path}\n")


if __name__ == "__main__":
    main()
