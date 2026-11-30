"""The split, the small samples and the baselines."""

import pytest

from baselines import most_common, tfidf
from evaluate import scores
from prepare import small_sample, split_tickets, texts_and_ids
from tickets_data import LABELS


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_split_sizes_and_no_overlap(seed):
    train, val, test = split_tickets(seed=seed)
    assert (len(train), len(val), len(test)) == (720, 240, 240)
    ids = [set(part["ticket_id"]) for part in (train, val, test)]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]


def test_small_sample_size_labels_and_source(split):
    train, val, test = split
    for n in (50, 150, 300):
        sample = small_sample(train, n, seed=1)
        assert len(sample) == n
        assert set(sample["label"]) == set(LABELS)
        assert set(sample["ticket_id"]) <= set(train["ticket_id"])


def test_tfidf_beats_the_most_common_label(split):
    train, val, _ = split
    texts, labels = texts_and_ids(small_sample(train, 300, 0))
    val_texts, val_labels = texts_and_ids(val)
    majority = scores(val_labels, most_common(texts, labels).predict(val_texts))
    words = scores(val_labels, tfidf(texts, labels).predict(val_texts))
    assert words["accuracy"] > majority["accuracy"] + 0.2
