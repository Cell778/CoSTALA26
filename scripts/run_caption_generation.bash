#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_caption_generation.bash \
    --input-dir /path/to/Clotho/metadata \
    --output-dir /path/to/Clotho/metadata_spatialized \
    [--split train|valid|test|all]

Required:
  --input-dir PATH       Metadata root produced by the SRIR simulation stage.
  --output-dir PATH      Output root for enriched metadata JSON files.

Options:
  --split NAME            Process train, valid, test, or all (default: all).
  --model-id NAME         Hugging Face/ModelScope model ID.
  --backend NAME          auto, modelscope, or transformers (default: auto).
  --device NAME           auto, cpu, mps, or cuda (default: auto).
  --batch-size N          Number of metadata files per generation batch.
  --max-new-tokens N      Maximum generated tokens per caption.
  --max-input-tokens N    Maximum prompt length.
  --python PATH           Python executable (default: python).
  -h, --help              Show this message.
EOF
}

input_dir=''
output_dir=''
split='all'
model_id='Qwen/Qwen3-8B'
backend='auto'
device='auto'
batch_size='32'
max_new_tokens='70'
max_input_tokens='512'
python_bin='python'

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-dir)
            input_dir="$2"
            shift 2
            ;;
        --output-dir)
            output_dir="$2"
            shift 2
            ;;
        --split)
            split="$2"
            shift 2
            ;;
        --model-id)
            model_id="$2"
            shift 2
            ;;
        --backend)
            backend="$2"
            shift 2
            ;;
        --device)
            device="$2"
            shift 2
            ;;
        --batch-size)
            batch_size="$2"
            shift 2
            ;;
        --max-new-tokens)
            max_new_tokens="$2"
            shift 2
            ;;
        --max-input-tokens)
            max_input_tokens="$2"
            shift 2
            ;;
        --python)
            python_bin="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$input_dir" || -z "$output_dir" ]]; then
    echo "--input-dir and --output-dir are required." >&2
    usage >&2
    exit 2
fi
if [[ ! -d "$input_dir" ]]; then
    echo "Input metadata directory does not exist: $input_dir" >&2
    exit 2
fi
if [[ "$split" != 'train' && "$split" != 'valid' && "$split" != 'test' && "$split" != 'all' ]]; then
    echo "--split must be train, valid, test, or all." >&2
    exit 2
fi
if [[ "$backend" != 'auto' && "$backend" != 'modelscope' && "$backend" != 'transformers' ]]; then
    echo "--backend must be auto, modelscope, or transformers." >&2
    exit 2
fi
if [[ "$device" != 'auto' && "$device" != 'cpu' && "$device" != 'mps' && "$device" != 'cuda' ]]; then
    echo "--device must be auto, cpu, mps, or cuda." >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
python_script="$repo_root/datasim/caption_generation_ms.py"

"$python_bin" "$python_script" \
    --input-dir "$input_dir" \
    --output-dir "$output_dir" \
    --split "$split" \
    --model-id "$model_id" \
    --backend "$backend" \
    --device "$device" \
    --batch-size "$batch_size" \
    --max-new-tokens "$max_new_tokens" \
    --max-input-tokens "$max_input_tokens"
