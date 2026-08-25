#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_train_CoSTALA.bash \
    --dataset-dir /path/to/datasets \
    [--accelerator cpu|gpu] \
    [--devices N] \
    [--batch-size N] \
    [--num-workers N]

Required:
  --dataset-dir PATH       Dataset root containing temporal_spatial_audio_text/.

Options:
  --accelerator NAME       cpu or gpu (default: cpu).
  --devices N              Number of devices (default: 1).
  --batch-size N           Per-device batch size (default: 6).
  --num-workers N          DataLoader workers (default: 4).
  --precision NAME         Trainer precision (default: 32).
  --max-epochs N           Number of training epochs (default: 15).
  --python PATH            Python executable (default: python).
  -h, --help               Show this message.
EOF
}

dataset_dir=''
accelerator='cpu'
devices='1'
batch_size='6'
num_workers='4'
precision='32'
max_epochs='15'
python_bin='python'

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset-dir)
            dataset_dir="$2"
            shift 2
            ;;
        --accelerator)
            accelerator="$2"
            shift 2
            ;;
        --devices)
            devices="$2"
            shift 2
            ;;
        --batch-size)
            batch_size="$2"
            shift 2
            ;;
        --num-workers)
            num_workers="$2"
            shift 2
            ;;
        --precision)
            precision="$2"
            shift 2
            ;;
        --max-epochs)
            max_epochs="$2"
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

if [[ -z "$dataset_dir" ]]; then
    echo "--dataset-dir is required." >&2
    usage >&2
    exit 2
fi
if [[ "$accelerator" != 'cpu' && "$accelerator" != 'gpu' ]]; then
    echo "--accelerator must be cpu or gpu." >&2
    exit 2
fi

# Accept either the datasets parent or the temporal_spatial_audio_text directory.
dataset_dir="${dataset_dir%/}"
if [[ -d "$dataset_dir/stClotho" && -d "$dataset_dir/stClotho_negative" ]]; then
    dataset_dir="$(dirname "$dataset_dir")"
fi

data_root="$dataset_dir/temporal_spatial_audio_text"
if [[ ! -d "$data_root/stClotho" ]]; then
    echo "Positive stClotho dataset was not found under: $data_root" >&2
    exit 2
fi
if [[ ! -d "$data_root/stClotho_negative" ]]; then
    echo "Negative stClotho dataset was not found under: $data_root" >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
cd "$repo_root"

for checkpoint in \
    "ckpts/EINV2-HTSAT-0.514.ckpt" \
    "ckpts/CLAP/630k-audioset-fusion-best.pt"; do
    if [[ ! -f "$checkpoint" ]]; then
        echo "Checkpoint was not found: $repo_root/$checkpoint" >&2
        exit 2
    fi
done

exec "$python_bin" src/train.py \
    experiment=CoSTALA \
    data=default-spatial-stClotho \
    paths.dataset_dir="$dataset_dir" \
    model.batch_size="$batch_size" \
    num_workers="$num_workers" \
    data.truncation=fusion \
    model.audio.ckpt_path='[ckpts/EINV2-HTSAT-0.514.ckpt,ckpts/CLAP/630k-audioset-fusion-best.pt]' \
    model.text.ckpt_path=ckpts/CLAP/630k-audioset-fusion-best.pt \
    +optimizer.kwargs.weight_decay=1e-6 \
    trainer.max_epochs="$max_epochs" \
    trainer.accelerator="$accelerator" \
    trainer.devices="$devices" \
    trainer.precision="$precision" \
    compile=false
