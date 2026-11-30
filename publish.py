"""Upload the model (with its card) and the Space to the Hugging Face Hub.

Sign in first with  hf auth login  (never put a token in the code), then run:
    python publish.py
"""

from pathlib import Path

from huggingface_hub import HfApi

from share import MODEL_DIR

MODEL_NAME = "support-ticket-router-distilbert"
SPACE_NAME = "support-ticket-router"
SPACE_DIR = Path(__file__).parent / "space"


def main() -> None:
    api = HfApi()
    user = api.whoami()["name"]

    model_id = f"{user}/{MODEL_NAME}"
    api.create_repo(model_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=MODEL_DIR, repo_id=model_id, repo_type="model")
    print(f"Model: https://huggingface.co/{model_id}")

    space_id = f"{user}/{SPACE_NAME}"
    # A free account may only host a Gradio Space on ZeroGPU hardware; without it
    # Hugging Face answers "402 Payment Required".
    api.create_repo(
        space_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="zero-a10g",
        exist_ok=True,
    )
    api.upload_folder(folder_path=SPACE_DIR, repo_id=space_id, repo_type="space")
    print(f"Space: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
