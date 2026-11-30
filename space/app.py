"""What runs on the Hugging Face Space: loads the published model from the Hub."""

import gradio as gr
from transformers import pipeline

try:  # only on ZeroGPU hardware; does nothing elsewhere
    import spaces

    gpu = spaces.GPU
except ImportError:

    def gpu(function):
        return function


MODEL = "adityalochan25/support-ticket-router-distilbert"
EMPTY_MESSAGE = "Please type a support message first."

classifier = pipeline("text-classification", model=MODEL)


@gpu
def classify(text: str) -> dict[str, float]:
    """A score for every queue. Empty text gets a clear message, not a crash."""
    if not text or not text.strip():
        raise gr.Error(EMPTY_MESSAGE)
    return {r["label"]: float(r["score"]) for r in classifier(text, top_k=None)}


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
