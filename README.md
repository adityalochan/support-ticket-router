# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: https://huggingface.co/adityalochan25/support-ticket-router-distilbert
Space: https://huggingface.co/spaces/adityalochan25/support-ticket-router

## What it does

Lakeshore Bike Share sorts short support messages by hand into four queues: **billing**, **bike_fault**, **station** and **account**. This project asks whether fine-tuning a pretrained model (`distilbert/distilbert-base-uncased`) is worth it when only a few hundred labelled messages exist. It compares the model fairly with two cheap baselines on the same rows. The best fine-tuned model is published on Hugging Face with a Gradio demo. The findings for the support lead are in [REPORT.md](REPORT.md).

## How to run it

```bash
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish

python run_experiments.py   # search, grid, final check: writes reports/ and model/
python app.py               # the app at http://127.0.0.1:7860, using model/
MODEL=adityalochan25/support-ticket-router-distilbert python app.py   # model from the Hub

python -m ruff format --check .
python -m ruff check .
python -m pytest            # 13 tests, about 10 seconds
```

`run_experiments.py` takes about 15 minutes on a laptop CPU, and its first run downloads the base model. The saved `model/` folder (about 270 MB) is in `.gitignore`, and `python run_experiments.py` recreates it.

## Data and split

- **The data.** `tickets_data.py` (provided, unchanged, committed on its own) makes 1,200 invented messages. Label counts: bike_fault 347, station 331, billing 277, account 245. About one message in eight is vague ("This happened again today."), and about one in ten mixes two topics and is labelled by the first.
- **The split, made once.** `prepare.split_tickets` makes a stratified 60/20/20 split with seed 42, before anything is fitted: 720 training, 240 validation and 240 test rows, with no overlap.
- **Small samples.** `prepare.small_sample` draws a stratified sample of 50, 150 or 300 rows from the training rows only. Each seed (0, 1, 2) draws a different sample.
- **Roles.** Training rows fit every method. Validation rows choose the settings and the final method. Test rows and my 40 messages are scored once, at the end.

## Methods

- **Most common label.** Always predicts the most common training label (`DummyClassifier`).
- **TF-IDF + logistic regression.** Word and word-pair weights (`ngram_range=(1, 2)`) and a logistic regression with `C=10`.
- **DistilBERT, head only.** The pretrained body is frozen, and only the new classification head (`pre_classifier` and `classifier`) learns.
- **DistilBERT, full.** Every layer learns.

**Fine-tuning settings.** Both variants use my own training loop (`finetune.py`) with AdamW, weight decay 0.01, a linear schedule with 10% warm-up, gradient clipping at 1.0 and batch size 16. Messages are truncated at 64 tokens, and a `DataCollatorWithPadding` pads each batch only to its longest message. The seed fixes the sample, the new head's starting weights and the batch order. The training loss and validation accuracy are logged every epoch (`reports/history.csv`).

**How I chose them.** I chose on the validation rows only, at 300 rows with seed 0, trying two learning rates per variant for 6 epochs (`reports/settings_search.csv`):

| Variant | Learning rate | Validation accuracy after epochs 1 to 6 |
|---|---|---|
| head only | 1e-3 | 0.42, 0.72, 0.70, 0.80, 0.78, 0.78 |
| head only | **1e-2** | 0.61, 0.75, 0.70, 0.81, 0.78, **0.79** |
| full | 3e-5 | 0.63, 0.86, 0.88, 0.90, 0.90, 0.90 |
| full | **1e-4** | 0.84, 0.90, 0.91, 0.90, 0.91, **0.92** |

I used **head only: lr 1e-2** and **full: lr 1e-4**, both for **6 epochs**, so both variants train for the same length.

**Fairness.** Every method trains on exactly the same sampled rows and is scored on the same 240 validation rows. One setting is not equal: the learning rate differs between the two variants, because each was tuned for itself.

## Results

Validation accuracy, mean over seeds 0, 1 and 2, with the range (`reports/results.csv`):

| Training rows | Most common | TF-IDF | Head only | Full fine-tune |
|---|---|---|---|---|
| 50 | 0.288 | 0.650 (0.646 to 0.658) | 0.664 (0.596 to 0.733) | **0.788** (0.762 to 0.800) |
| 150 | 0.288 | 0.808 (0.792 to 0.817) | 0.804 (0.771 to 0.829) | **0.885** (0.862 to 0.908) |
| 300 | 0.288 | 0.844 (0.817 to 0.883) | 0.812 (0.788 to 0.838) | **0.919** (0.912 to 0.929) |

![Learning curve](reports/learning_curve.png)

Full fine-tuning is best at every size. At 150 and 300 rows its worst seed beats TF-IDF's best seed. Head-only is no better than TF-IDF. One full fine-tuning run takes about 20 seconds on a laptop CPU, head-only about 11 seconds, and TF-IDF less than a tenth of a second.

**Final check.** The final method was chosen as the highest mean validation accuracy at 300 rows: **full fine-tuning**. Then the seed-0 models trained on 300 rows were scored once on the 240 test rows (`reports/final.json`):

| Method | Test accuracy | Test macro F1 |
|---|---|---|
| Most common label | 0.292 | 0.113 |
| TF-IDF | 0.858 | 0.857 |
| **Full fine-tune** | **0.904** | **0.905** |

![Confusion matrix](reports/confusion_matrix.png)

The test result matches validation (0.904 against 0.919). Of the model's 23 test errors, 20 are on the 32 vague messages, whose label cannot be known from the text. On the other 208 messages, accuracy is 98.6%.

## Your own 40 messages

`data/own_messages.csv` holds 40 messages I wrote myself, ten per queue. They are short and long, use other wording, and include typos and slang ("statment", "accoutn", "lol", "idk"). They were never used for training or choosing settings, and were scored once:

| Method | Test accuracy | Own messages accuracy |
|---|---|---|
| Most common label | 0.292 | 0.250 |
| TF-IDF | 0.858 | 0.700 |
| Full fine-tune | 0.904 | 0.900 |

For the fine-tuned model the result matches the test result (0.900 against 0.904). For TF-IDF it does not: it drops 16 points (0.858 to 0.700). So the generated messages flatter TF-IDF, which relies on the generator's repeated words, but not the fine-tuned model.

## Publishing

- **Model.** `run_experiments.py` saves the seed-0, 300-row full fine-tuned model to `model/` and writes its model card (`model/README.md`). The card has a settings block (licence, base model, task) and the sections Intended use, Training data, Results (the baselines next to the model on the same rows) and Limitations. `python publish.py` uploads both to the model repository above.
- **Space.** `publish.py` also uploads `space/` (`app.py`, `requirements.txt` and a `README.md` with the Space settings) to the Space above, which loads the model from the Hub. A free account is refused a CPU Space ("402 Payment Required"), so it runs on free ZeroGPU hardware. ZeroGPU only supports torch up to 2.13.0, so `space/requirements.txt` pins `torch==2.13.0`, while the local environment uses 2.15.0.
- **No secrets.** Signing in is done with `hf auth login` on my own computer. No token appears in the code or the history.

## Tests

`python -m pytest` runs 11 test functions (13 cases). Each uses a tiny sample and one epoch where training is involved:

- the split sizes and no overlap, for seeds 0, 7 and 42 (parametrized)
- the small sample has the right size, all four labels, and training rows only
- TF-IDF beats the most common label on validation
- tokenization truncates a long message at 64 tokens, does not pad short ones, and keeps the labels
- freezing leaves only `pre_classifier` and `classifier` trainable
- head-only training at a large learning rate leaves every body weight unchanged, while the head changes
- full fine-tuning changes the body, and the same seed repeats the run exactly
- the model memorizes a batch of 8 messages
- a saved model reloads and gives the same prediction
- the model card has the settings block, the four headings and the word "invented"
- the app returns a score for all four queues summing to 1, and a clear error for empty text

## Limitations

- **Invented data.** All 1,200 messages are generated from a small set of sentence patterns. My 40 messages show TF-IDF drops on other wording. The fine-tuned model held up on them, but 40 messages are too few to promise the same on real customers.
- **A ceiling from vague messages.** About one in eight messages cannot be sorted from its text, so no model can reach 100%, and the model's confident score on such a message is a guess.
- **Mixed topics.** A message about two problems is labelled only by the first. The model cannot send it to two queues.
- **Small evidence.** Three seeds, 240 test rows and 40 own messages give rough numbers. A difference of one or two points should not be trusted.
- **A suggestion, not a decision.** The model should suggest a queue to a person, not route messages on its own.
