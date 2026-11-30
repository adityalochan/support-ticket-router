# Should we fine-tune a model to sort support messages?

**Result.** With 300 labelled messages, fully fine-tuning DistilBERT averaged **0.919** validation accuracy over three seeds (range 0.912 to 0.929), against **0.844** (0.817 to 0.883) for the best baseline, TF-IDF with logistic regression. On the test rows, scored once, it reached **0.904** accuracy (macro F1 0.905) against **0.858** (0.857) for TF-IDF.

**Where fine-tuning helped and where it did not** (`reports/learning_curve.png`). Fine-tuning the whole model beat TF-IDF at every size. At 50 rows it scored 0.788 against 0.650, at 150 it scored 0.885 against 0.808, and at 300 it scored 0.919 against 0.844. At 150 and 300 rows the seed ranges do not overlap. Training only the new head did **not** help. It matched TF-IDF at 150 rows (0.804 against 0.808) and fell below it at 300 rows (0.812 against 0.844), with overlapping ranges.

**Why.**
- **Labels that cannot be known from the text.** This is the main limit, and I checked it. On the test rows, 20 of the fine-tuned model's 23 errors were on the 32 vague messages such as "This happened again today." On the other 208 messages it was 98.6% accurate. So 0.90 is close to the ceiling for this data.
- **TF-IDF relies on repeated wording.** I checked this with my own messages (below): when the wording changed, TF-IDF lost 16 points and the fine-tuned model almost none.
- **The learning rate suits one variant, not the other.** On validation, head-only needed lr 1e-2 and full fine-tuning lr 1e-4 (`reports/settings_search.csv`). With two rates tried each, head-only may be under-tuned.
- **Seed noise.** I checked it with three seeds. At 300 rows the worst fine-tuned seed (0.912) beat the best TF-IDF seed (0.883).

**My own 40 messages.** I wrote these like customers type, with typos, slang and very short messages. The fine-tuned model scored 0.900 on them, matching its 0.904 on test. TF-IDF fell from 0.858 to 0.700. So the generated data flatters TF-IDF, which leans on the generator's repeated sentence patterns, but not the fine-tuned model.

**Recommendation.** Use the fully fine-tuned model to suggest a queue, with a person confirming it. It was the most accurate on every check, and it held up best on wording it had not seen. A training run takes about 20 seconds on a laptop CPU, so the cost is small. If labelled data grows to thousands of messages and TF-IDF catches up, the cheaper TF-IDF model would be enough.

**What this cannot tell you.** All training and test messages are invented, and only 40 are in real-style wording. So these results cannot show how the model does on real customers' messages, in other languages, or for topics outside the four queues.
