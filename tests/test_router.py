"""Unit tests for best-of-N routing logic, using fake backends and a fake judge
(no models, no audio). The real engines are exercised by examples/run.py.
"""
import os

import pytest

from tts_router.backends import TTSBackend
from tts_router.router import TTSRouter


class FakeBackend(TTSBackend):
    def __init__(self, name, is_available=True, langs=None, fail=False):
        self.name = name
        self._available = is_available
        self._langs = langs
        self._fail = fail

    def available(self):
        return self._available

    def supports(self, lang):
        return self._langs is None or lang in self._langs

    def synth(self, text, out_path, lang="en", seed=None):
        if self._fail:
            raise RuntimeError("engine exploded")
        with open(out_path, "wb"):
            pass


class FakeJudge:
    """Scores each candidate from a {backend_name: [scores per seed]} table."""

    def __init__(self, scores):
        self.scores = scores

    def score(self, wav_path, ref_text, lang=None):
        base = os.path.basename(wav_path)          # "<backend>_seed<N>.wav"
        name, seed = base.rsplit("_seed", 1)
        return self.scores[name][int(seed.split(".")[0])]


def test_picks_lowest_cer_across_backends(tmp_path):
    router = TTSRouter(
        [FakeBackend("fast"), FakeBackend("slow")],
        FakeJudge({"fast": [0.30], "slow": [0.05]}),
    )
    best, cands = router.synth_best("hi", out_dir=str(tmp_path))
    assert best.backend == "slow"
    assert best.cer == 0.05
    assert len(cands) == 2


def test_best_of_n_selects_best_seed(tmp_path):
    router = TTSRouter(
        [FakeBackend("mms")],
        FakeJudge({"mms": [0.20, 0.02, 0.15]}),
        n_per_backend=3,
    )
    best, cands = router.synth_best("hi", out_dir=str(tmp_path))
    assert (best.backend, best.seed, best.cer) == ("mms", 1, 0.02)
    assert len(cands) == 3


def test_candidates_returned_sorted_ascending(tmp_path):
    router = TTSRouter(
        [FakeBackend("a"), FakeBackend("b")],
        FakeJudge({"a": [0.5], "b": [0.1]}),
    )
    _, cands = router.synth_best("hi", out_dir=str(tmp_path))
    assert [c.cer for c in cands] == sorted(c.cer for c in cands)


def test_unavailable_backend_is_excluded(tmp_path):
    router = TTSRouter(
        [FakeBackend("gone", is_available=False), FakeBackend("here")],
        FakeJudge({"here": [0.1]}),
    )
    assert [b.name for b in router.backends] == ["here"]
    best, _ = router.synth_best("hi", out_dir=str(tmp_path))
    assert best.backend == "here"


def test_no_available_backends_raises():
    with pytest.raises(RuntimeError, match="No TTS backends available"):
        TTSRouter([FakeBackend("gone", is_available=False)], FakeJudge({}))


def test_failing_backend_drops_out_of_the_race(tmp_path):
    router = TTSRouter(
        [FakeBackend("flaky", fail=True), FakeBackend("solid")],
        FakeJudge({"solid": [0.2]}),
    )
    best, cands = router.synth_best("hi", out_dir=str(tmp_path))
    assert best.backend == "solid"
    assert len(cands) == 1


def test_unsupported_language_is_filtered(tmp_path):
    router = TTSRouter(
        [FakeBackend("en_only", langs={"en"}), FakeBackend("multi")],
        FakeJudge({"multi": [0.3]}),
    )
    best, cands = router.synth_best("hola", lang="es", out_dir=str(tmp_path))
    assert best.backend == "multi"
    assert len(cands) == 1


def test_all_backends_failing_raises(tmp_path):
    router = TTSRouter([FakeBackend("flaky", fail=True)], FakeJudge({}))
    with pytest.raises(RuntimeError, match="All backends failed"):
        router.synth_best("hi", out_dir=str(tmp_path))
