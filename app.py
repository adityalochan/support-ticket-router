"""The Gradio app. Run it with:  python app.py

It loads the model from the folder model/ by default. To load the published
model from the Hugging Face Hub instead:  MODEL=<user>/<model> python app.py
"""

import os

import gradio as gr

from share import MODEL_DIR, label_scores, load_classifier

MODEL = os.environ.get("MODEL", str(MODEL_DIR))
EMPTY_MESSAGE = "Please type a support message first."

_classifier = None


def classifier():
    """Load the model once, the first time it is needed."""
    global _classifier
    if _classifier is None:
        _classifier = load_classifier(MODEL)
    return _classifier


def classify(text: str) -> dict[str, float]:
    """A score for every queue. Empty text gets a clear message, not a crash."""
    if not text or not text.strip():
        raise gr.Error(EMPTY_MESSAGE)
    return label_scores(classifier(), text)


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=3, label="Support message"),
    outputs=gr.Label(num_top_classes=4, label="Queue"),
    title="Lakeshore support ticket router",
    description="Suggests the queue for a support message: billing, bike_fault, "
    "station or account.",
    examples=[
        ["I was charged twice for the same ride yesterday."],
        ["The back tire went flat a few minutes into my trip."],
        ["Every dock at the stop near my office was full."],
        ["I can't log in after resetting my password."],
    ],
)

if __name__ == "__main__":
    demo.launch()
