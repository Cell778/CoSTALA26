#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_temporal_caption_generation.bash \
    --input-dir /path/to/stClotho/metadata \
    --output-dir /path/to/stClotho/metadata_temporal \
    [--split train|valid|test|all]

Required:
  --input-dir PATH          Combined metadata root containing train/valid/test.
  --output-dir PATH         Output root for temporal metadata.

Options:
  --split NAME              train, valid, test, or all (default: all).
  --model-id NAME           Local model directory or model identifier.
  --backend NAME            auto, modelscope, or transformers (default: auto).
  --device NAME             auto, cpu, mps, or cuda (default: auto).
  --file-batch-size N       Number of files prepared per batch (default: 200).
  --prompt-batch-size N     Number of prompts generated per batch (default: 64).
  --max-new-tokens N        Maximum generated tokens per caption (default: 60).
  --python PATH             Python executable (default: python).
  -h, --help                Show this message.
EOF
}

input_dir=''
output_dir=''
split='all'
model_id='Qwen/Qwen3-8B'
backend='auto'
device='auto'
file_batch_size='200'
prompt_batch_size='64'
max_new_tokens='60'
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
        --file-batch-size)
            file_batch_size="$2"
            shift 2
            ;;
        --prompt-batch-size)
            prompt_batch_size="$2"
            shift 2
            ;;
        --max-new-tokens)
            max_new_tokens="$2"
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
python_script="$repo_root/datasim/caption_generation_temporal_ms.py"

"$python_bin" "$python_script" \
    --input-dir "$input_dir" \
    --output-dir "$output_dir" \
    --split "$split" \
    --model-id "$model_id" \
    --backend "$backend" \
    --device "$device" \
    --file-batch-size "$file_batch_size" \
    --prompt-batch-size "$prompt_batch_size" \
    --max-new-tokens "$max_new_tokens"
