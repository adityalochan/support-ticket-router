"""Save the fine-tuned model, write its model card, and load it back."""

from pathlib import Path

import pandas as pd
from transformers import pipeline

from finetune import BASE_MODEL, SETTINGS

MODEL_DIR = Path(__file__).parent / "model"
CARD_HEADINGS = ["## Intended use", "## Training data", "## Results", "## Limitations"]


def save_model(model, tokenizer, folder: str | Path) -> Path:
    """Write the weights, the configuration and the tokenizer files to a folder."""
    folder = Path(folder)
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder


def load_classifier(folder_or_model_id: str | Path):
    """A text-classification pipeline from a local folder or a Hub model id."""
    return pipeline("text-classification", model=str(folder_or_model_id))


def label_scores(classifier, text: str) -> dict[str, float]:
    """The score for every queue, in the form Gradio's Label component accepts."""
    return {
        item["label"]: float(item["score"]) for item in classifier(text, top_k=None)
    }


def write_model_card(
    path: Path, variant: str, final: dict, results: pd.DataFrame
) -> None:
    """The model repository's README: settings block, then the four sections."""
    n = final["n_train"]
    largest = results[results["n_train"] == n]
    summary = largest.groupby("method")["val_accuracy"].agg(["mean", "min", "max"])
    lines = []
    for method, r in summary.iterrows():
        test = final["test"].get(method)
        tested = f"{test['accuracy']:.3f} | {test['macro_f1']:.3f}" if test else "– | –"
        val = f"{r['mean']:.3f} ({r['min']:.3f} to {r['max']:.3f})"
        lines.append(f"| {method} | {val} | {tested} |")
    rows = "\n".join(lines)
    settings = SETTINGS[variant]
    card = f"""---
license: apache-2.0
base_model: {BASE_MODEL}
pipeline_tag: text-classification
language: en
---

# Support ticket router (DistilBERT, {variant.replace("_", " ")})

Suggests which of four queues a short Lakeshore Bike Share support message
belongs to: billing, bike_fault, station or account.

## Intended use

A suggestion for a person sorting support messages, who makes the final call.
It is a course exercise (AIGC 5005, Lab 09). It is not for automatic routing
without review, and not for messages in languages other than English.

## Training data

{n} messages, a stratified sample from the training part of 1,200 invented
messages made by `tickets_data.py` (60/20/20 split, seed 42). About one message
in eight says nothing about its topic and one in ten mixes two topics.
Fine-tuned from `{BASE_MODEL}` ({variant.replace("_", " ")}), learning rate
{settings["lr"]}, {settings["epochs"]} epochs, batch size 16, seed 0, chosen on
the validation rows.

## Results

Every method was trained on the same {n} rows and scored on the same 240
validation rows (mean over seeds 0, 1 and 2, with the range) and once on the
same 240 test rows (seed 0).

| Method | Validation accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|
{rows}

## Limitations

- **The training text was invented.** It repeats a small set of sentence
  patterns, so scores on real customer messages are likely to be lower.
- About one message in eight cannot be sorted from its text at all, so no
  model can reach 100%.
- A message that mixes two topics is labelled by the first one only.
"""
    path.write_text(card, encoding="utf-8")
