"""Fine-tune DistilBERT for the four queues, with a training loop you can read."""

import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from evaluate import scores
from tickets_data import LABELS

BASE_MODEL = "distilbert/distilbert-base-uncased"
ID2LABEL = dict(enumerate(LABELS))
MAX_LENGTH = 64  # the longest generated message is about 50 tokens

# Chosen on the validation rows (see reports/settings_search.csv).
# Tried at 300 rows, seed 0: head_only 1e-3 and 1e-2, full 3e-5 and 1e-4, 6 epochs.
SETTINGS = {
    "head_only": {"lr": 1e-2, "epochs": 6},
    "full": {"lr": 1e-4, "epochs": 6},
}
BATCH_SIZE = 16


def load_base(model_name: str = BASE_MODEL):
    """The pretrained tokenizer and DistilBERT with a new, randomly started head."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id={label: i for i, label in ID2LABEL.items()},
    )
    return model, tokenizer


def encode(tokenizer, texts: list[str], labels: list[int]) -> list[dict]:
    """Tokenize without padding and truncate at MAX_LENGTH; keep each label."""
    enc = tokenizer(texts, truncation=True, max_length=MAX_LENGTH)
    return [
        {
            "input_ids": enc["input_ids"][i],
            "attention_mask": enc["attention_mask"][i],
            "labels": labels[i],
        }
        for i in range(len(texts))
    ]


def make_loader(tokenizer, texts, labels, batch_size, shuffle, seed=0) -> DataLoader:
    """The collator pads each batch to its own longest message only."""
    return DataLoader(
        encode(tokenizer, texts, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


def freeze_body(model) -> int:
    """Stop the pretrained DistilBERT layers learning. Returns trainable params."""
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_proba(model, tokenizer, texts: list[str]) -> torch.Tensor:
    """The probability of every queue for every text, shape (len(texts), 4)."""
    model.eval()
    loader = make_loader(tokenizer, texts, [0] * len(texts), 64, False)
    out = []
    for batch in loader:
        batch.pop("labels")
        out.append(torch.softmax(model(**batch).logits, dim=-1))
    return torch.cat(out)


def predict(model, tokenizer, texts: list[str]) -> list[int]:
    return predict_proba(model, tokenizer, texts).argmax(dim=-1).tolist()


def fine_tune(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    head_only: bool = False,
    lr: float = 5e-5,
    epochs: int = 5,
    seed: int = 0,
    batch_size: int = BATCH_SIZE,
):
    """Train, log the training loss and validation accuracy every epoch.

    The seed fixes the new head's starting weights and the batch order.
    Returns the model, the tokenizer and the history (one row per epoch).
    """
    set_seed(seed)  # before the head is created
    model, tokenizer = load_base()
    if head_only:
        freeze_body(model)
    loader = make_loader(tokenizer, train_texts, train_labels, batch_size, True, seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    total = epochs * len(loader)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in loader:
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            running += loss.item()
        val = scores(val_labels, predict(model, tokenizer, val_texts))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running / len(loader), 4),
                "val_accuracy": val["accuracy"],
            }
        )
    return model, tokenizer, history
