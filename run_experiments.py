"""Run everything and write reports/.  Run it with:  python run_experiments.py

1. A small search for each fine-tuning variant's learning rate and epochs,
   on the validation rows only (reports/settings_search.csv).
2. Every method on the same samples of 50, 150 and 300 rows, three seeds each,
   scored on the same validation rows (reports/results.csv, learning_curve.png).
3. The final choice on validation, then the test rows and my 40 messages once
   (reports/final.json, confusion_matrix.png), and the saved model in model/.
"""

import json
import time
from pathlib import Path

import pandas as pd

from baselines import most_common, tfidf
from evaluate import save_confusion_matrix, save_learning_curve, scores
from finetune import SETTINGS, fine_tune, predict
from prepare import (
    load_own_messages,
    small_sample,
    split_tickets,
    texts_and_ids,
)
from share import MODEL_DIR, save_model, write_model_card

REPORTS = Path(__file__).parent / "reports"
SIZES = (50, 150, 300)
SEEDS = (0, 1, 2)
SEARCH = {"head_only": (1e-3, 1e-2), "full": (3e-5, 1e-4)}
SEARCH_EPOCHS = 6


def search_settings(train, val) -> pd.DataFrame:
    """Try two learning rates per variant at 300 rows, seed 0; log every epoch."""
    texts, labels = texts_and_ids(small_sample(train, max(SIZES), 0))
    val_texts, val_labels = texts_and_ids(val)
    rows = []
    for variant, rates in SEARCH.items():
        for lr in rates:
            _, _, history = fine_tune(
                texts,
                labels,
                val_texts,
                val_labels,
                head_only=variant == "head_only",
                lr=lr,
                epochs=SEARCH_EPOCHS,
                seed=0,
            )
            rows += [{"variant": variant, "lr": lr, **h} for h in history]
            print(variant, lr, [h["val_accuracy"] for h in history], flush=True)
    return pd.DataFrame(rows)


def run_grid(train, val):
    """Every method on the same sampled rows and the same validation rows."""
    val_texts, val_labels = texts_and_ids(val)
    rows, histories, kept = [], [], {}
    for n in SIZES:
        for seed in SEEDS:
            texts, labels = texts_and_ids(small_sample(train, n, seed))
            for name, fit in (("most_common", most_common), ("tfidf", tfidf)):
                started = time.perf_counter()
                model = fit(texts, labels)
                result = scores(val_labels, model.predict(val_texts))
                rows.append(
                    {"method": name, "n_train": n, "seed": seed}
                    | {f"val_{k}": v for k, v in result.items()}
                    | {"seconds": round(time.perf_counter() - started, 2)}
                )
                kept[(name, n, seed)] = model
            for variant, settings in SETTINGS.items():
                started = time.perf_counter()
                model, tokenizer, history = fine_tune(
                    texts,
                    labels,
                    val_texts,
                    val_labels,
                    head_only=variant == "head_only",
                    seed=seed,
                    **settings,
                )
                result = scores(val_labels, predict(model, tokenizer, val_texts))
                rows.append(
                    {"method": variant, "n_train": n, "seed": seed}
                    | {f"val_{k}": v for k, v in result.items()}
                    | {"seconds": round(time.perf_counter() - started, 2)}
                )
                histories += [
                    {"method": variant, "n_train": n, "seed": seed, **h}
                    for h in history
                ]
                if n == max(SIZES) and seed == SEEDS[0]:
                    kept[(variant, n, seed)] = (model, tokenizer)
            print(f"n={n} seed={seed} done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(histories), kept


def predictions(kept_model, texts):
    if isinstance(kept_model, tuple):
        model, tokenizer = kept_model
        return predict(model, tokenizer, texts)
    return list(kept_model.predict(texts))


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    train, val, test = split_tickets()

    search = search_settings(train, val)
    search.to_csv(REPORTS / "settings_search.csv", index=False)

    results, histories, kept = run_grid(train, val)
    results.to_csv(REPORTS / "results.csv", index=False)
    histories.to_csv(REPORTS / "history.csv", index=False)
    save_learning_curve(results, REPORTS / "learning_curve.png")

    # Final choice: highest mean validation accuracy at the largest size.
    largest = results[results["n_train"] == max(SIZES)]
    means = largest.groupby("method")["val_accuracy"].mean()
    chosen = str(means.idxmax())
    best_fine_tuned = max(SETTINGS, key=lambda v: means[v])
    print(means.round(4).to_dict(), "chosen:", chosen, flush=True)

    # Test rows and my own messages, scored once, by the seed-0 models at 300 rows.
    test_texts, test_labels = texts_and_ids(test)
    own_texts, own_labels = texts_and_ids(load_own_messages())
    final = {
        "chosen_method": chosen,
        "chosen_on": f"mean validation accuracy at n_train={max(SIZES)}",
        "validation_mean_accuracy": means.round(4).to_dict(),
        "n_train": max(SIZES),
        "seed": SEEDS[0],
        "test": {},
        "own_messages": {},
    }
    for method in dict.fromkeys(["most_common", "tfidf", best_fine_tuned, chosen]):
        model = kept[(method, max(SIZES), SEEDS[0])]
        test_pred = predictions(model, test_texts)
        final["test"][method] = scores(test_labels, test_pred)
        final["own_messages"][method] = scores(
            own_labels, predictions(model, own_texts)
        )
        if method == chosen:
            save_confusion_matrix(
                test_labels,
                test_pred,
                f"Test rows: {chosen}, {max(SIZES)} training rows",
                REPORTS / "confusion_matrix.png",
            )
    (REPORTS / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2))

    # Save the best fine-tuned model and its card (published with publish.py).
    model, tokenizer = kept[(best_fine_tuned, max(SIZES), SEEDS[0])]
    save_model(model, tokenizer, MODEL_DIR)
    write_model_card(MODEL_DIR / "README.md", best_fine_tuned, final, results)


if __name__ == "__main__":
    main()
