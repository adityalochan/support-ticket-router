"""The split, made once, and small stratified training samples."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import LABELS, make_tickets

SEED = 42
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
OWN_MESSAGES = Path(__file__).parent / "data" / "own_messages.csv"


def split_tickets(
    frame: pd.DataFrame | None = None, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 split into training, validation and test rows."""
    if frame is None:
        frame = make_tickets()  # default arguments: everyone gets the same rows
    train, rest = train_test_split(
        frame, train_size=0.6, stratify=frame["label"], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=seed
    )
    return train, val, test


def small_sample(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """A stratified sample of n rows, taken from the training rows only."""
    if n >= len(train):
        return train
    sample, _ = train_test_split(
        train, train_size=n, stratify=train["label"], random_state=seed
    )
    return sample


def texts_and_ids(rows: pd.DataFrame) -> tuple[list[str], list[int]]:
    """Texts and label numbers, in the form the models take."""
    return rows["text"].tolist(), [LABEL2ID[label] for label in rows["label"]]


def load_own_messages() -> pd.DataFrame:
    """The 40 messages I wrote myself. Never used for training or choosing."""
    return pd.read_csv(OWN_MESSAGES)
