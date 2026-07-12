"""Unit tests for the round-trip judge's CER metric (pure logic, no models)."""
from tts_router.judge import char_error_rate


def test_identical_strings_score_zero():
    assert char_error_rate("the quick brown fox", "the quick brown fox") == 0.0


def test_both_empty_score_zero():
    assert char_error_rate("", "") == 0.0


def test_empty_reference_nonempty_hypothesis_scores_one():
    assert char_error_rate("", "anything") == 1.0


def test_single_substitution():
    # one edit over a 3-char reference
    assert char_error_rate("abc", "abd") == 1 / 3


def test_insertion_and_deletion():
    assert char_error_rate("abc", "abxc") == 1 / 3
    assert char_error_rate("abc", "ac") == 1 / 3


def test_normalization_ignores_case_and_punctuation():
    # ASR transcripts differ in casing/punctuation; the gate must not care
    assert char_error_rate("Hello, World!", "hello world") == 0.0


def test_normalization_collapses_whitespace():
    assert char_error_rate("a  b\tc", "a b c") == 0.0


def test_accents_are_significant():
    # normalization keeps letters, so a dropped accent is a real error
    ref, hyp = "café", "cafe"
    assert char_error_rate(ref, hyp) == 1 / 4


def test_completely_wrong_hypothesis_scores_high():
    assert char_error_rate("abcd", "wxyz") == 1.0
