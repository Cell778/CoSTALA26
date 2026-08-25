#!/usr/bin/env python3
"""Generate single-event spatial captions for Clotho metadata.

This script enriches each metadata JSON with a compass direction and a list of
model-generated spatialized captions. It does not concatenate audio or create
temporal captions; use ``combine_clotho_random.py`` and
``caption_generation_temporal_ms.py`` for those stages.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm


INSTRUCTION = (
    "Write one natural, concise English sentence describing the sound and its "
    "direction. Avoid repeating words or giving multiple versions."
)


def build_direction(azimuth: float) -> str:
    """Map an azimuth in degrees to one of eight compass directions."""
    if -22.5 < azimuth <= 22.5:
        return "south"
    if 22.5 < azimuth <= 67.5:
        return "southeast"
    if 67.5 < azimuth <= 112.5:
        return "east"
    if 112.5 < azimuth <= 157.5:
        return "northeast"
    if -67.5 <= azimuth < -22.5:
        return "southwest"
    if -112.5 <= azimuth < -67.5:
        return "west"
    if -157.5 <= azimuth < -112.5:
        return "northwest"
    return "north"


def prepare_prompts(metadata_path: Path) -> tuple[dict[str, Any], list[str]]:
    """Load one metadata file, add its direction, and build model prompts."""
    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata, dict):
        raise ValueError(f"Metadata must be a JSON object: {metadata_path}")
    if "azi" not in metadata:
        raise KeyError(f"Missing 'azi' in {metadata_path}")

    captions = metadata.get("caption", [])
    if isinstance(captions, str):
        captions = [captions]
    if not isinstance(captions, list) or not captions:
        raise ValueError(f"'caption' must be a non-empty list: {metadata_path}")

    direction = build_direction(float(metadata["azi"]))
    metadata["direction"] = f"The sound is coming from the {direction}."
    prompts = [
        f'{INSTRUCTION}\nSound: "{str(caption).strip()}", direction: {direction}.'
        for caption in captions
    ]
    return metadata, prompts


def clean_generated(text: str, prompt: str) -> str:
    """Remove prompt text and keep the first generated sentence."""
    if prompt in text:
        text = text.split(prompt, 1)[1]
    text = text.strip().splitlines()[0] if text.strip() else ""
    text = re.split(r"[.?!]", text, maxsplit=1)[0].strip()
    return f"{text}." if text else "The sound is present."


def load_text_model(
    model_id: str,
    backend: str,
    device_name: str,
):
    """Load a ModelScope or Transformers causal language model."""
    if device_name == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        elif torch.backends.mps.is_available():
            device_name = "mps"
        else:
            device_name = "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS was requested, but it is unavailable in this PyTorch environment. "
            "Verify that torch.backends.mps.is_available() returns True."
        )

    model_loader = None
    tokenizer_loader = None
    selected_backend = backend
    if backend in ("auto", "modelscope"):
        try:
            from modelscope import AutoModelForCausalLM, AutoTokenizer

            model_loader = AutoModelForCausalLM
            tokenizer_loader = AutoTokenizer
            selected_backend = "modelscope"
        except ImportError:
            if backend == "modelscope":
                raise ImportError(
                    "ModelScope is not installed. Install it or use --backend transformers."
                )

    if model_loader is None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "Neither ModelScope nor Transformers is available. Install one explicitly."
            ) from error
        model_loader = AutoModelForCausalLM
        tokenizer_loader = AutoTokenizer
        selected_backend = "transformers"

    use_cuda = device_name == "cuda"
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if use_cuda:
        load_kwargs["device_map"] = "auto"
        load_kwargs["torch_dtype"] = torch.bfloat16
    elif device_name == "mps":
        load_kwargs["torch_dtype"] = torch.float16

    print(f"Loading {model_id} with {selected_backend} on {device_name}...")
    model = model_loader.from_pretrained(model_id, **load_kwargs).eval()
    if device_name == "mps":
        model = model.to(device_name)
    tokenizer = tokenizer_loader.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only models require left padding for batched generation.
    tokenizer.padding_side = "left"

    return model, tokenizer, device_name


def process_metadata(
    input_dir: Path,
    output_dir: Path,
    split: str,
    model_id: str,
    backend: str,
    device_name: str,
    batch_size: int,
    max_new_tokens: int,
    max_input_tokens: int,
) -> None:
    """Generate spatialized captions while preserving the input directory tree."""
    input_dir = input_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    source_dir = input_dir if split == "all" else input_dir / split
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Metadata input directory was not found: {source_dir}")

    metadata_files = sorted(source_dir.rglob("*.json"))
    if not metadata_files:
        raise FileNotFoundError(f"No JSON metadata files were found in {source_dir}")

    model, tokenizer, device_name = load_text_model(model_id, backend, device_name)
    prepared = [(path, *prepare_prompts(path)) for path in metadata_files]

    for start in tqdm(range(0, len(prepared), batch_size), desc=f"Processing {split}"):
        batch = prepared[start:start + batch_size]
        prompts = [prompt for _, _, file_prompts in batch for prompt in file_prompts]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
        )
        if device_name != "cpu":
            inputs = {key: value.to(device_name) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                top_p=0.9,
                temperature=0.2,
                repetition_penalty=1.2,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                num_beams=1,
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        cursor = 0
        for metadata_path, metadata, file_prompts in batch:
            count = len(file_prompts)
            generated = decoded[cursor:cursor + count]
            cursor += count
            metadata["spatialized_caption"] = [
                clean_generated(text, prompt)
                for text, prompt in zip(generated, file_prompts)
            ]

            relative_path = metadata_path.relative_to(source_dir)
            destination = output_dir / (relative_path if split == "all" else Path(split) / relative_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4, ensure_ascii=False)

    print(f"Processed {len(metadata_files)} metadata files into {output_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate per-event spatialized captions for Clotho metadata."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "valid", "test", "all"), default="all")
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--backend", choices=("auto", "modelscope", "transformers"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=70)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    args = parser.parse_args()

    if args.batch_size < 1 or args.max_new_tokens < 1 or args.max_input_tokens < 1:
        parser.error("Batch size and token limits must be positive integers.")

    process_metadata(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        split=args.split,
        model_id=args.model_id,
        backend=args.backend,
        device_name=args.device,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_input_tokens=args.max_input_tokens,
    )


if __name__ == "__main__":
    main()
