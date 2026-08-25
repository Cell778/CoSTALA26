#!/usr/bin/env python3
"""Generate temporal-spatial captions for paired audio metadata.

The input metadata must contain two ``audio_segments`` records. Each record
must already include a ``spatialized_caption`` list, usually produced by
``caption_generation_ms.py``. This script adds the top-level
``temporal_spatial_caption`` field and does not modify the source audio.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm


NUM_CAPTIONS = 5
MAX_NEW_TOKENS = 60

# Stable connector variation is selected per metadata filename.
CONNECTORS = [
    "then", "next", "after that", "following that", "afterwards",
    "soon after", "shortly after", "soon thereafter", "moments later",
    "right after", "later", "a moment later", "a little later",
    "before long", "in the next moment", "in the following moment",
    "and then", "and later", "subsequently", "thereafter",
    "not long after", "immediately after", "directly after",
    "soon afterwards", "in quick succession",
]

DIRECTION_WORDS = {
    "north", "northeast", "east", "southeast",
    "south", "southwest", "west", "northwest",
}

# These phrases commonly indicate that the model returned meta-commentary.
BAD_WORD_STRINGS = [
    "Sound 1", "Sound 2", "sound 1", "sound 2", "Output", "Output:",
    "Example", "Now merge", "Okay", "OK", "Alright", "Let's", "I need",
    "Here is", "Here's", "merged:", "Combine:", "Description:", "Result:",
]


def extract_direction_words(text: str) -> set[str]:
    """Extract compass-direction words from a caption."""
    lower = (text or "").lower()
    return {
        direction for direction in DIRECTION_WORDS
        if re.search(rf"\b{re.escape(direction)}\b", lower)
    }


def stable_rng(key: str) -> random.Random:
    """Create a deterministic random generator from a string key."""
    seed = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
    return random.Random(seed)


def pick_connectors_for_file(filename: str, count: int) -> list[str]:
    """Select stable, per-file connector phrases."""
    rng = stable_rng(filename)
    if len(CONNECTORS) >= count:
        return rng.sample(CONNECTORS, k=count)
    return [rng.choice(CONNECTORS) for _ in range(count)]


def build_prompt(first: str, second: str, connector: str) -> str:
    """Build a constrained prompt for one ordered pair of captions."""
    return (
        "Task: Write ONE natural English sentence combining two sequential sound descriptions.\n"
        "Rules:\n"
        "- Sound 1 happens first, Sound 2 happens next.\n"
        f"- Use the connector phrase exactly once: \"{connector}\".\n"
        "- Keep the direction words exactly as written (do not replace with synonyms).\n"
        "- Do NOT add labels, commentary, thoughts, or extra sentences.\n"
        "- Output ONLY the final sentence.\n\n"
        f"Sentence 1: {first}\n"
        f"Sentence 2: {second}\n"
        "Final sentence:"
    )


def prepare_prompts_paired(metadata_path: Path) -> dict[str, Any] | None:
    """Prepare five paired prompts from one combined metadata file."""
    with metadata_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    segments = data.get("audio_segments")
    if not isinstance(segments, list) or len(segments) < 2:
        return None

    first_metadata = segments[0].get("metadata", {})
    second_metadata = segments[1].get("metadata", {})
    first_captions = first_metadata.get("spatialized_caption", [])
    second_captions = second_metadata.get("spatialized_caption", [])
    if not isinstance(first_captions, list) or not isinstance(second_captions, list):
        return None
    if len(first_captions) < NUM_CAPTIONS or len(second_captions) < NUM_CAPTIONS:
        return None

    connectors = pick_connectors_for_file(metadata_path.name, NUM_CAPTIONS)
    prompt_pairs = []
    for index in range(NUM_CAPTIONS):
        first = str(first_captions[index]).strip()
        second = str(second_captions[index]).strip()
        connector = connectors[index]
        prompt_pairs.append({
            "prompt": build_prompt(first, second, connector),
            "connector": connector,
            "needed_dirs": sorted(extract_direction_words(first) | extract_direction_words(second)),
            "first_spatialized": first,
            "second_spatialized": second,
        })

    return {
        "metafile": metadata_path,
        "prompt_pairs": prompt_pairs,
        "first_audio": segments[0].get("filename", ""),
        "second_audio": segments[1].get("filename", ""),
        "original_data": data,
    }


def clean_generated(text: str) -> str:
    """Remove common model artifacts and keep one sentence."""
    text = (text or "").strip()
    text = text.splitlines()[0].strip() if text else text
    for prefix in ("Combined description:", "Description:", "Output:", "Answer:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    text = text.strip('"\'')
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    match = re.search(r"^(.+?[.!?])\s", text)
    if match:
        text = match.group(1).strip()
    elif text and text[-1] not in ".!?":
        text += "."

    for pattern in (
        r"^(Okay|OK|Well|So|Now|Let's see|Here|Alright)[,\s]+",
        r"\s+(Okay|OK|Well|So|Now|Let's see)[,.\s]*$",
    ):
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    return text.strip()


def build_bad_words_ids(tokenizer) -> list[list[int]]:
    """Convert forbidden phrases into tokenizer IDs for constrained decoding."""
    result = []
    for phrase in BAD_WORD_STRINGS:
        ids = tokenizer(phrase, add_special_tokens=False).input_ids
        if ids:
            result.append(ids)
    return result


def connector_pattern(connector: str) -> re.Pattern:
    """Match a connector as an independent phrase."""
    phrase = (connector or "").strip().lower()
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")


def is_valid_output(text: str, connector: str, needed_dirs: list[str]) -> bool:
    """Validate connector use, direction preservation, and output length."""
    if not text:
        return False
    lower = text.lower()
    banned = r"\b(sound\s*\d+|output|example|now merge|i need|let's|okay|alright|here's|here is|merged)\b"
    if re.search(banned, lower):
        return False
    pattern = connector_pattern(connector)
    if pattern.search(lower) is None or len(pattern.findall(lower)) != 1:
        return False
    if any(re.search(rf"\b{re.escape(direction)}\b", lower) is None for direction in needed_dirs):
        return False
    return len(text.split()) <= 40


def fallback_template(first: str, second: str, connector: str) -> str:
    """Combine the source captions without rewriting them."""
    result = f"{first.strip().rstrip('.!?')}, {connector} {second.strip()}"
    result = re.sub(r"\s+", " ", result).strip()
    return result if result.endswith((".", "!", "?")) else result + "."


def load_model(model_id: str, backend: str, device_name: str):
    """Load a local or remote model using ModelScope or Transformers."""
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
        raise RuntimeError("MPS was requested, but it is unavailable in this PyTorch environment.")

    model_loader = tokenizer_loader = None
    selected_backend = backend
    if backend in ("auto", "modelscope"):
        try:
            from modelscope import AutoModelForCausalLM, AutoTokenizer
            model_loader, tokenizer_loader = AutoModelForCausalLM, AutoTokenizer
            selected_backend = "modelscope"
        except ImportError:
            if backend == "modelscope":
                raise ImportError("ModelScope is not installed; use --backend transformers.")
    if model_loader is None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model_loader, tokenizer_loader = AutoModelForCausalLM, AutoTokenizer
            selected_backend = "transformers"
        except ImportError as error:
            raise ImportError("Install ModelScope or Transformers before running this script.") from error

    load_kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if device_name == "cuda":
        load_kwargs.update(device_map="auto", torch_dtype=torch.bfloat16)
    elif device_name == "mps":
        load_kwargs["torch_dtype"] = torch.float16

    print(f"Loading {model_id} with {selected_backend} on {device_name}...")
    model = model_loader.from_pretrained(model_id, **load_kwargs).eval()
    if device_name == "mps":
        model = model.to(device_name)
    tokenizer = tokenizer_loader.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer, device_name


def iter_batches(items: list[Path], batch_size: int):
    """Yield successive file batches."""
    for index in range(0, len(items), batch_size):
        yield items[index:index + batch_size]


def process_split(
    input_dir: Path,
    output_dir: Path,
    split: str,
    model,
    tokenizer,
    device_name: str,
    file_batch_size: int,
    prompt_batch_size: int,
    max_new_tokens: int,
) -> None:
    """Generate temporal captions for one split."""
    split_dir = input_dir / split
    if not split_dir.is_dir():
        print(f"Warning: split directory not found: {split_dir}")
        return
    # Recursively include negative-sample subdirectories such as temporal/ and spatial/.
    metadata_files = sorted(split_dir.rglob("*.json"))
    output_split_dir = output_dir / split
    output_split_dir.mkdir(parents=True, exist_ok=True)
    bad_words_ids = build_bad_words_ids(tokenizer)

    file_bar = tqdm(metadata_files, desc=f"{split}: files", unit="file")
    for file_batch in iter_batches(metadata_files, file_batch_size):
        all_prompts: list[str] = []
        file_indices: list[int] = []
        caption_indices: list[int] = []
        file_data: list[dict[str, Any]] = []

        for metadata_path in file_batch:
            prepared = prepare_prompts_paired(metadata_path)
            file_bar.update(1)
            if prepared is None:
                continue
            file_index = len(file_data)
            file_data.append(prepared)
            for caption_index, pair in enumerate(prepared["prompt_pairs"]):
                all_prompts.append(pair["prompt"])
                file_indices.append(file_index)
                caption_indices.append(caption_index)

        if not all_prompts:
            continue

        generated = [""] * len(all_prompts)
        prompt_bar = tqdm(total=len(all_prompts), desc=f"{split}: prompts", unit="prompt", leave=False)
        for start in range(0, len(all_prompts), prompt_batch_size):
            batch_prompts = all_prompts[start:start + prompt_batch_size]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            if device_name != "cpu":
                inputs = {key: value.to(device_name) for key, value in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=4,
                    repetition_penalty=1.05,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                    bad_words_ids=bad_words_ids,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            prompt_length = inputs["input_ids"].shape[1]
            decoded = tokenizer.batch_decode(outputs[:, prompt_length:], skip_special_tokens=True)
            for offset, raw in enumerate(decoded):
                item_index = start + offset
                file_index = file_indices[item_index]
                caption_index = caption_indices[item_index]
                pair = file_data[file_index]["prompt_pairs"][caption_index]
                cleaned = clean_generated(raw)
                generated[item_index] = (
                    cleaned if is_valid_output(cleaned, pair["connector"], pair["needed_dirs"])
                    else fallback_template(pair["first_spatialized"], pair["second_spatialized"], pair["connector"])
                )
            prompt_bar.update(len(batch_prompts))
        prompt_bar.close()

        captions_by_file = [[None] * NUM_CAPTIONS for _ in file_data]
        for index, text in enumerate(generated):
            captions_by_file[file_indices[index]][caption_indices[index]] = text

        for index, item in enumerate(file_data):
            captions = captions_by_file[index]
            for caption_index, caption in enumerate(captions):
                if caption is None:
                    pair = item["prompt_pairs"][caption_index]
                    captions[caption_index] = fallback_template(
                        pair["first_spatialized"], pair["second_spatialized"], pair["connector"]
                    )
            output_data = item["original_data"].copy()
            output_data["temporal_spatial_caption"] = captions
            output_data["generation_info"] = {
                "model": str(model.config._name_or_path),
                "first_audio": item["first_audio"],
                "second_audio": item["second_audio"],
                "num_captions": len(captions),
                "decode": {
                    "do_sample": False,
                    "num_beams": 4,
                    "repetition_penalty": 1.05,
                    "no_repeat_ngram_size": 3,
                    "max_new_tokens": max_new_tokens,
                },
                "connectors": CONNECTORS,
            }
            relative_path = item["metafile"].relative_to(split_dir)
            output_file = output_split_dir / relative_path
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with output_file.open("w", encoding="utf-8") as file:
                json.dump(output_data, file, indent=2, ensure_ascii=False)
    file_bar.close()


def main() -> None:
    """Parse CLI arguments and generate temporal-spatial captions."""
    parser = argparse.ArgumentParser(description="Generate temporal captions for paired spatial audio metadata.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Input metadata root containing train/valid/test.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output metadata root.")
    parser.add_argument("--split", choices=("train", "valid", "test", "all"), default="all")
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--backend", choices=("auto", "modelscope", "transformers"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--file-batch-size", type=int, default=200)
    parser.add_argument("--prompt-batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()
    if args.file_batch_size < 1 or args.prompt_batch_size < 1 or args.max_new_tokens < 1:
        parser.error("Batch sizes and token limits must be positive integers.")

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_dir.is_dir():
        parser.error(f"Input metadata directory does not exist: {input_dir}")
    model, tokenizer, device_name = load_model(args.model_id, args.backend, args.device)
    splits = ("train", "valid", "test") if args.split == "all" else (args.split,)
    for split in splits:
        process_split(
            input_dir, output_dir, split, model, tokenizer, device_name,
            args.file_batch_size, args.prompt_batch_size, args.max_new_tokens,
        )
    print(f"All done. Output directory: {output_dir}")


if __name__ == "__main__":
    main()
