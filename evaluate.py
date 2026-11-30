"""Scores, the confusion matrix and the learning curve."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from tickets_data import LABELS


def scores(labels, predicted) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "macro_f1": round(float(f1_score(labels, predicted, average="macro")), 4),
    }


def save_confusion_matrix(labels, predicted, title: str, path: Path) -> None:
    matrix = confusion_matrix(labels, predicted, labels=range(len(LABELS)))
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def save_learning_curve(results: pd.DataFrame, path: Path) -> None:
    """Mean validation accuracy against training size, with the min-max over seeds."""
    summary = (
        results.groupby(["method", "n_train"])["val_accuracy"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    for method, rows in summary.groupby("method", sort=False):
        ax.plot(rows["n_train"], rows["mean"], marker="o", label=method)
        ax.fill_between(rows["n_train"], rows["min"], rows["max"], alpha=0.2)
    ax.set(
        xlabel="training examples",
        ylabel="validation accuracy",
        title="Learning curve (line: mean of 3 seeds, band: min to max)",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
