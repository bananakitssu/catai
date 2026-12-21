from scripts.evaluate_base import repeated_ngram_fraction


def test_repeated_ngram_fraction_detects_duplicate_ngrams():
    assert repeated_ngram_fraction([1, 2, 3, 1, 2, 3], n=3) == 1 / 3


def test_repeated_ngram_fraction_handles_short_sequences():
    assert repeated_ngram_fraction([1, 2], n=3) == 0.0


def test_repeated_ngram_fraction_rejects_invalid_ngram_size():
    import pytest

    with pytest.raises(ValueError, match="n must be positive"):
        repeated_ngram_fraction([1, 2, 3], n=0)
