"""Tokenization, freezing, fine-tuning, saving, the model card and the app."""

import gradio as gr
import pandas as pd
import pytest
import torch

import app
from finetune import MAX_LENGTH, encode, fine_tune, freeze_body, load_base, predict
from share import CARD_HEADINGS, label_scores, load_classifier, write_model_card
from tickets_data import LABELS


def body_state(model) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in model.distilbert.state_dict().items()}


def test_tokenization_truncates_and_keeps_labels():
    _, tokenizer = load_base()
    long_text = "my bike chain keeps slipping off " * 60
    rows = encode(tokenizer, ["short one", long_text], [2, 1])
    assert len(rows[1]["input_ids"]) == MAX_LENGTH
    assert len(rows[0]["input_ids"]) < MAX_LENGTH  # not padded to the maximum
    assert [row["labels"] for row in rows] == [2, 1]


def test_freeze_leaves_only_the_head_trainable():
    model, _ = load_base()
    freeze_body(model)
    trainable = {
        n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad
    }
    assert trainable == {"pre_classifier", "classifier"}


def test_head_only_training_leaves_the_body_unchanged(tiny):
    (texts, labels), (val_texts, val_labels) = tiny
    fresh, _ = load_base()
    before = body_state(fresh)
    # A large learning rate: if the body were not frozen, it would surely move.
    model, _, _ = fine_tune(
        texts, labels, val_texts, val_labels, head_only=True, lr=1e-2, epochs=1
    )
    after = model.distilbert.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert not torch.equal(
        fresh.classifier.weight, model.classifier.weight
    )  # the head did learn


def test_full_fine_tuning_changes_the_body_and_repeats_with_a_seed(tiny):
    (texts, labels), (val_texts, val_labels) = tiny
    before = body_state(load_base()[0])
    first, _, history1 = fine_tune(texts, labels, val_texts, val_labels, epochs=1)
    _, _, history2 = fine_tune(texts, labels, val_texts, val_labels, epochs=1)
    after = first.distilbert.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    assert history1 == history2


def test_fine_tuned_model_memorizes_a_tiny_batch(tiny):
    (texts, labels), _ = tiny
    texts, labels = texts[:8], labels[:8]
    model, tokenizer, history = fine_tune(
        texts, labels, texts, labels, lr=1e-4, epochs=12, batch_size=8
    )
    assert predict(model, tokenizer, texts) == labels
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_saved_model_reloads_with_the_same_prediction(saved_model):
    model, tokenizer, folder = saved_model
    text = "The dock would not let go of my bike."
    expected = predict(model, tokenizer, [text])[0]
    reloaded = load_classifier(folder)
    best = max(label_scores(reloaded, text).items(), key=lambda kv: kv[1])[0]
    assert best == LABELS[expected]


def test_model_card_has_the_required_headings(tmp_path):
    results = pd.DataFrame(
        {
            "method": ["tfidf", "full"],
            "n_train": [300, 300],
            "val_accuracy": [0.8, 0.85],
        }
    )
    final = {
        "n_train": 300,
        "test": {
            "tfidf": {"accuracy": 0.8, "macro_f1": 0.8},
            "full": {"accuracy": 0.85, "macro_f1": 0.85},
        },
    }
    path = tmp_path / "README.md"
    write_model_card(path, "full", final, results)
    card = path.read_text()
    assert card.startswith("---\nlicense:")
    assert "base_model: distilbert/distilbert-base-uncased" in card
    for heading in CARD_HEADINGS:
        assert heading in card
    assert "invented" in card


def test_app_scores_every_queue_and_refuses_empty_text(saved_model, monkeypatch):
    monkeypatch.setattr(app, "_classifier", load_classifier(saved_model[2]))
    result = app.classify("I was billed twice this month.")
    assert set(result) == set(LABELS)
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-4)
    for empty in ("", "   "):
        with pytest.raises(gr.Error, match="type a support message"):
            app.classify(empty)
