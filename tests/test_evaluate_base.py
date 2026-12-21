from scripts.evaluate_base import repeated_ngram_fraction


def test_repeated_ngram_fraction_detects_duplicate_ngrams():
    assert repeated_ngram_fraction([1, 2, 3, 1, 2, 3], n=3) == 0.25


def test_repeated_ngram_fraction_handles_short_sequences():
    assert repeated_ngram_fraction([1, 2], n=3) == 0.0


def test_repeated_ngram_fraction_rejects_invalid_ngram_size():
    import pytest

    with pytest.raises(ValueError, match="n must be positive"):
        repeated_ngram_fraction([1, 2, 3], n=0)


def test_evaluation_uses_losses_for_the_selected_checkpoint_epoch():
    from scripts.evaluate_base import selected_training_losses

    selected_epoch, train_loss, validation_loss = selected_training_losses({
        "train_losses": [2.0, 1.5, 1.7],
        "validation_losses": [2.1, 1.6, 1.8],
        "selected_epoch": 2,
    })

    assert selected_epoch == 2
    assert train_loss == 1.5
    assert validation_loss == 1.6
