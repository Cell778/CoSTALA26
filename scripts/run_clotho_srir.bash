#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_clotho_srir.bash \
    --clotho-dir /path/to/Clotho \
    --output-dir /path/to/output \
    --backend tau-srir \
    --tau-srir-db /path/to/TAU-SRIR_DB \
    [--split train|valid|test|all]

Required:
  --clotho-dir PATH    Clotho root containing development/, validation/, evaluation/
                        and the clotho_captions_*.csv files.
  --output-dir PATH    Directory where audio/ and metadata/ will be created.

Options:
  --backend NAME       tau-srir (default) or pyroomacoustics.
  --tau-srir-db PATH   TAU-SRIR DB root. Required for tau-srir mode.
  --split NAME         train, valid, test, or all (default: train).
  --use-radial-filters Enable MATLAB radial filters; valid only for pyroomacoustics.
  --python PATH        Python executable (default: python).
  -h, --help           Show this message.
EOF
}

clotho_dir=''
output_dir=''
tau_srir_db=''
backend='tau-srir'
split='train'
python_bin='python'
use_radial_filters=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clotho-dir)
            clotho_dir="$2"
            shift 2
            ;;
        --output-dir)
            output_dir="$2"
            shift 2
            ;;
        --tau-srir-db)
            tau_srir_db="$2"
            shift 2
            ;;
        --backend)
            backend="$2"
            shift 2
            ;;
        --split)
            split="$2"
            shift 2
            ;;
        --use-radial-filters)
            use_radial_filters=true
            shift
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

if [[ -z "$clotho_dir" || -z "$output_dir" ]]; then
    echo "--clotho-dir and --output-dir are required." >&2
    usage >&2
    exit 2
fi
if [[ "$backend" != 'tau-srir' && "$backend" != 'pyroomacoustics' ]]; then
    echo "--backend must be tau-srir or pyroomacoustics." >&2
    exit 2
fi
if [[ "$split" != 'train' && "$split" != 'valid' && "$split" != 'test' && "$split" != 'all' ]]; then
    echo "--split must be train, valid, test, or all." >&2
    exit 2
fi
if [[ "$backend" == 'tau-srir' && -z "$tau_srir_db" ]]; then
    echo "--tau-srir-db is required with --backend tau-srir." >&2
    exit 2
fi
if [[ "$backend" == 'tau-srir' && "$use_radial_filters" == true ]]; then
    echo "--use-radial-filters is only valid with --backend pyroomacoustics." >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
python_script="$repo_root/datasim/audio_simulation.py"

run_split() {
    local target_split="$1"
    local command=(
        "$python_bin" "$python_script"
        --clotho_dir "$clotho_dir"
        --output_dir "$output_dir"
        --dataset_type "$target_split"
        --srir_backend "$backend"
    )

    if [[ "$backend" == 'tau-srir' ]]; then
        command+=(--tau_srir_db "$tau_srir_db")
    fi
    if [[ "$use_radial_filters" == true ]]; then
        command+=(--use_radial_filters)
    fi

    "${command[@]}"
}

if [[ "$split" == 'all' ]]; then
    for target_split in train valid test; do
        run_split "$target_split"
    done
else
    run_split "$split"
fi
