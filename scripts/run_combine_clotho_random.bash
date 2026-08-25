#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_combine_clotho_random.bash \
    --input-dir /path/to/spatialized_Clotho \
    --metadata-dir /path/to/spatialized_Clotho/metadata_spatialized \
    --positive-output-dir /path/to/stClotho \
    --negative-output-dir /path/to/stClotho_negative \
    [--split train|valid|test|all]

Required:
  --input-dir PATH             Input root containing audio/{split}.
  --metadata-dir PATH          Optional metadata root containing {split}/; defaults to input-dir/metadata.
  --positive-output-dir PATH   Root for positive temporal samples.
  --negative-output-dir PATH   Root for temporal and spatial negative samples.

Options:
  --split NAME                 train, valid, test, or all (default: all).
  --train-samples N            Number of train samples (default: 10000).
  --valid-samples N            Number of validation samples (default: 3000).
  --test-samples N             Number of test samples (default: 3000).
  --seed N                     Base random seed (default: 42).
  --python PATH                Python executable (default: python).
  -h, --help                  Show this message.
EOF
}

input_dir=''
metadata_dir=''
positive_output_dir=''
negative_output_dir=''
split='all'
train_samples='10000'
valid_samples='3000'
test_samples='3000'
seed='42'
python_bin='python'

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-dir)
            input_dir="$2"
            shift 2
            ;;
        --metadata-dir)
            metadata_dir="$2"
            shift 2
            ;;
        --positive-output-dir)
            positive_output_dir="$2"
            shift 2
            ;;
        --negative-output-dir)
            negative_output_dir="$2"
            shift 2
            ;;
        --split)
            split="$2"
            shift 2
            ;;
        --train-samples)
            train_samples="$2"
            shift 2
            ;;
        --valid-samples)
            valid_samples="$2"
            shift 2
            ;;
        --test-samples)
            test_samples="$2"
            shift 2
            ;;
        --seed)
            seed="$2"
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

if [[ -z "$input_dir" || -z "$positive_output_dir" || -z "$negative_output_dir" ]]; then
    echo "--input-dir, --positive-output-dir, and --negative-output-dir are required." >&2
    usage >&2
    exit 2
fi
if [[ ! -d "$input_dir" ]]; then
    echo "Input directory does not exist: $input_dir" >&2
    exit 2
fi
if [[ -n "$metadata_dir" && ! -d "$metadata_dir" ]]; then
    echo "Metadata directory does not exist: $metadata_dir" >&2
    exit 2
fi
if [[ "$split" != 'train' && "$split" != 'valid' && "$split" != 'test' && "$split" != 'all' ]]; then
    echo "--split must be train, valid, test, or all." >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
python_script="$repo_root/datasim/combine_clotho_random.py"

command=(
    "$python_bin" "$python_script"
    --input-dir "$input_dir"
    --positive-output-dir "$positive_output_dir"
    --negative-output-dir "$negative_output_dir"
    --split "$split"
    --train-samples "$train_samples"
    --valid-samples "$valid_samples"
    --test-samples "$test_samples"
    --seed "$seed"
)
if [[ -n "$metadata_dir" ]]; then
    command+=(--metadata-dir "$metadata_dir")
fi

"${command[@]}"
