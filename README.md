# CoSTALA: Compositional Spatio-Temporal Audio-Language Alignment via Multi-Grain Hierarchical Contrastive Learning

CoSTALA is a training paradigm to solve "context drift" in spatio-temporal audio-language alignment.

CoSTALA achieves explicit modeling of temporal dependencies, and successfully anchors individual acoustic events to preserve their semantic purity, by constructing a multi-granularity hierarchical loss function system.

<img width="440" height="365" alt="image" src="https://github.com/user-attachments/assets/1791485d-0618-47e9-8b0b-632ba028c8c2" />

## 0. Installation

Create a Python environment and install PyTorch for the target platform first.
Use the official PyTorch selector for the appropriate CPU, CUDA, or Apple
Silicon build, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The `modelscope` and `mat73` packages are needed for the local caption/TAU
workflows. MATLAB is only required when using the optional
`--use-radial-filters` mode in the `pyroomacoustics` SRIR script.

## 1. Data Preparation

CoSTALA uses spatialized synthetic data based on the Clotho dataset. The
repository supports two SRIR backends: measured FOA RIRs from TAU-SRIR DB and
room responses generated dynamically with `pyroomacoustics`.

### Clotho directory layout

The directory passed to `--clotho-dir` must contain the original audio splits
and their caption files:

```text
Clotho/
├── development/
├── validation/
├── evaluation/
├── clotho_captions_development.csv
├── clotho_captions_validation.csv
└── clotho_captions_evaluation.csv
```

Run the commands below from the repository root. Replace every `/path/to/...`
value with a path on your machine.

The Clotho dataset could be found: https://zenodo.org/records/3490684
### SRIR with pyroomacoustics

This mode does not require TAU-SRIR DB:

```bash
bash scripts/run_clotho_srir.bash \
  --clotho-dir "/path/to/Clotho" \
  --output-dir "/path/to/Clotho_Spatial_pyroom" \
  --backend pyroomacoustics \
  --split all
```

### SRIR with TAU-SRIR DB

The TAU directory must contain `rirdata.mat` and the required `rirs_*.mat`
files:

```bash
bash scripts/run_clotho_srir.bash \
  --clotho-dir "/path/to/Clotho" \
  --tau-srir-db "/path/to/TAU-SRIR_DB" \
  --output-dir "/path/to/Clotho_Spatial_tau" \
  --backend tau-srir \
  --split all
```

For a single split, replace `--split all` with `--split train`,
`--split valid`, or `--split test`.

Both commands create the following output structure and write one metadata
JSON file for each spatialized audio file:

```text
Clotho_Spatial_*/
├── audio/{train,valid,test}/*.flac
└── metadata/{train,valid,test}/*.json
```

The generated metadata includes the original caption, source azimuth/elevation,
original audio duration, and backend-specific simulation parameters. The
`direction` and `spatialized_caption` fields are added by the next caption
generation stage.

### Single-event spatial captions

After SRIR generation, generate a spatialized caption for each individual
event. This stage requires a local Transformers or ModelScope installation and
the selected language model:

```bash
bash scripts/run_caption_generation.bash \
  --input-dir "/path/to/Clotho_Spatial_pyroom/metadata" \
  --output-dir "/path/to/Clotho_Spatial_pyroom/metadata_spatialized" \
  --split all \
  --backend transformers \
  --device cuda
```

Use `--device cpu` when CUDA is unavailable. The output metadata adds
`direction` and `spatialized_caption`, which are required by the subsequent
temporal-caption stage. Keep the audio root and the enriched metadata root
available as separate paths, for example:

```text
Clotho_Spatial_pyroom/
├── audio/
├── metadata/                 # Metadata written by the SRIR stage
└── metadata_spatialized/     # Metadata written by the LLM caption stage
```

### Combine temporal events and negatives

After single-event spatial captions are ready, randomly select two different
events and create one positive temporal sample plus one temporal negative and
one spatial negative for each successful pair:

```bash
bash scripts/run_combine_clotho_random.bash \
  --input-dir "/path/to/Clotho_Spatial_pyroom" \
  --metadata-dir "/path/to/Clotho_Spatial_pyroom/metadata_spatialized" \
  --positive-output-dir "/path/to/stClotho" \
  --negative-output-dir "/path/to/stClotho_negative" \
  --split all
```

Here, `--input-dir` supplies the SRIR audio, while `--metadata-dir` supplies
the LLM-enriched JSON files. If `--metadata-dir` is omitted, the script falls
back to `--input-dir/metadata`.

The default counts are 10,000 training pairs, 3,000 validation pairs, and
3,000 test pairs. Each pair produces:

```text
positive
temporal negative
spatial negative
```


### Temporal-spatial captions

Generate the top-level `temporal_spatial_caption` field after combining the
events. Process positive and negative metadata separately. The second command
recursively processes both `temporal/` and `spatial/` negative subdirectories.
Writing output to the input directory updates the metadata in place, so the
existing training dataset paths remain valid:

```bash
# Positive temporal samples
bash scripts/run_temporal_caption_generation.bash \
  --input-dir "/path/to/stClotho/metadata" \
  --output-dir "/path/to/stClotho/metadata" \
  --split all \
  --backend modelscope \
  --model-id "/path/to/local/Qwen3-8B" \
  --device cuda

# Temporal and spatial negative samples
bash scripts/run_temporal_caption_generation.bash \
  --input-dir "/path/to/stClotho_negative/metadata" \
  --output-dir "/path/to/stClotho_negative/metadata" \
  --split all \
  --backend modelscope \
  --model-id "/path/to/local/Qwen3-8B" \
  --device cuda
```

To preserve the original combined JSON files, choose a different
`--output-dir` instead. In that case, configure the training data loader to
read the new metadata locations.

## 2. Training

### Final dataset layout

The `stClotho` loader reads the positive and negative datasets from the same
dataset root. The final layout should be:

```text
<dataset-dir>/
└── temporal_spatial_audio_text/
    ├── stClotho/
    │   ├── audio/{train,valid,test}/*.flac
    │   └── metadata/{train,valid,test}/*.json
    └── stClotho_negative/
        ├── audio/{train,valid,test}/temporal/*.flac
        ├── audio/{train,valid,test}/spatial/*.flac
        └── metadata/{train,valid,test}/
            ├── temporal/*.json
            └── spatial/*.json
```

Each positive sample must have a matching temporal negative and spatial
negative with the same numeric ID. Every final metadata file must contain
`temporal_spatial_caption`.

### Checkpoints

The training code expects these pretrained checkpoints at paths relative to
the repository root:

```text
ckpts/
├── EINV2-HTSAT-0.514.ckpt
└── CLAP/
    └── 630k-audioset-fusion-best.pt
```

The EINV2 checkpoint initializes the sound-event/DOA branch. The CLAP
checkpoint initializes the semantic audio and text branches.

#### LAION-CLAP checkpoint

The fusion checkpoint can be downloaded from the LAION-CLAP model repository:

```bash
mkdir -p ckpts/CLAP
wget -O ckpts/CLAP/630k-audioset-fusion-best.pt \
  "https://huggingface.co/lukewys/laion_clap/resolve/main/630k-audioset-fusion-best.pt?download=true"
```

#### EINV2 checkpoint

`EINV2-HTSAT-0.514.ckpt` is the pretrained checkpoint used by
the sound-event and DOA branch.

```bash
mkdir -p ckpts
wget -O ckpts/EINV2-HTSAT-0.514.ckpt \
  "https://huggingface.co/datasets/Jinbo-HU/PSELDNets/resolve/main/model/EINV2-HTSAT-AGG1-0.514.ckpt?download=true"
```


### CoSTALA training

The main CoSTALA experiment is `CoSTALA`. The training wrapper checks
the dataset and checkpoint paths before launching Hydra:

```bash
bash scripts/run_train_CoSTALA.bash \
  --dataset-dir "/path/to/datasets"
```

`--dataset-dir` can point either to the parent dataset directory or directly
to `temporal_spatial_audio_text`. For example, both of these forms are
accepted:

```text
/path/to/datasets
/path/to/datasets/temporal_spatial_audio_text
```

The directory must contain `stClotho` and `stClotho_negative`.

The wrapper defaults to CPU training with batch size 6, four data-loader
workers, 32-bit precision, 15 epochs, and `compile=false`. For an NVIDIA GPU:

```bash
bash scripts/run_train_CoSTALA.bash \
  --dataset-dir "/path/to/datasets" \
  --accelerator gpu \
  --devices 1 \
  --num-workers 8
```
