"""Shared fixtures: the split, made once, and one tiny fine-tuned model."""

import pytest

from finetune import fine_tune
from prepare import small_sample, split_tickets, texts_and_ids
from share import save_model


@pytest.fixture(scope="session")
def split():
    return split_tickets()


@pytest.fixture(scope="session")
def tiny(split):
    """16 training rows and 16 validation rows, enough to exercise the code."""
    train, val, _ = split
    return (
        texts_and_ids(small_sample(train, 16, 0)),
        texts_and_ids(small_sample(val, 16, 0)),
    )


@pytest.fixture(scope="session")
def saved_model(tiny, tmp_path_factory):
    """A one-epoch fine-tuned model saved to a temporary folder."""
    (texts, labels), (val_texts, val_labels) = tiny
    model, tokenizer, _ = fine_tune(
        texts, labels, val_texts, val_labels, lr=5e-5, epochs=1, seed=0
    )
    folder = tmp_path_factory.mktemp("model")
    save_model(model, tokenizer, folder)
    return model, tokenizer, folder
