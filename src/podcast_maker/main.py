import torch
from transformers import pipeline
from datasets import load_dataset
from pathlib import Path
import re


def main():
    model_path = Path("../../models")

    # config
    model_id = "kotoba-tech/kotoba-whisper-v1.0"
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = "mps"  # m4
    model_kwargs = {"attn_implementation": "sdpa"}
    generate_kwargs = {"language": "ja", "task": "transcribe"}

    # load model
    if model_path.is_dir():
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model_path,
            torch_dtype=torch_dtype,
            device=device,
            model_kwargs=model_kwargs,
        )
    else:
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            torch_dtype=torch_dtype,
            device=device,
            model_kwargs=model_kwargs,
        )
        pipe.save_pretrained("../../models/")

    # text = pipe(dataset[10]["audio"], generate_kwargs=generate_kwargs)["text"]
    # print(text)


if __name__ == "__main__":
    main()
