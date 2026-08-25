#!/usr/bin/env python3
"""
Randomly combine spatialized Clotho audio files into temporal sequences.
Also generate temporal-order and spatial-configuration negative samples.
"""

import json
import random
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import soundfile as sf
import numpy as np
from tqdm import tqdm


def get_audio_files_ending_with_0(audio_dir: Path) -> List[Path]:
    """Return all audio files ending in ``_0.flac``, sorted by name."""
    audio_files = sorted([f for f in audio_dir.glob('*_0.flac')])
    return audio_files


def load_metadata(json_path: Path) -> Dict:
    """Load one metadata JSON file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def concatenate_audios(audio_files: List[Path]) -> Tuple[np.ndarray, int]:
    """
    Concatenate audio files in order without overlap.
    
    Returns:
        concatenated_audio: Concatenated audio array.
        sample_rate: Audio sample rate.
    """
    audio_segments = []
    sample_rate = None
    
    for audio_file in audio_files:
        audio, sr = sf.read(audio_file)
        if sample_rate is None:
            sample_rate = sr
        elif sr != sample_rate:
            raise ValueError(f"Sample-rate mismatch: {audio_file} has {sr}, expected {sample_rate}")
        
        audio_segments.append(audio)
    
    # Join all audio segments.
    concatenated_audio = np.concatenate(audio_segments, axis=0)
    
    return concatenated_audio, sample_rate


def merge_metadata(json_files: List[Path]) -> Dict:
    """
    Merge metadata from multiple source files.
    
    Returns:
        merged_metadata: A dictionary containing all segment metadata.
    """
    merged = {
        "audio_segments": [],
        "num_segments": len(json_files)
    }
    
    for json_file in json_files:
        metadata = load_metadata(json_file)
        merged["audio_segments"].append({
            "filename": json_file.stem,
            "metadata": metadata
        })
    
    return merged


def save_audio_and_metadata(audio: np.ndarray, sample_rate: int, 
                            metadata: Dict, output_path: Path, 
                            json_path: Path):
    """Save an audio file and its metadata JSON."""
    sf.write(output_path, audio, sample_rate)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)


def process_split(input_base: Path, positive_output_base: Path, 
                 negative_output_base: Path, split: str, 
                 num_samples: int = 10000, seed: int = 42,
                 metadata_base: Path | None = None):
    """
    Process one split (train, valid, or test).
    
    Args:
        input_base: Input dataset root.
        positive_output_base: Positive-sample output root.
        negative_output_base: Negative-sample output root.
        split: ``train``, ``test``, or ``valid``.
        num_samples: Number of successful samples to generate.
        seed: Random seed.
        metadata_base: Optional metadata root. Defaults to ``input_base/metadata``.
    """
    # Set the random seed for reproducible pair selection.
    random.seed(seed)
    
    # Set input paths.
    audio_dir = input_base / 'audio' / split
    metadata_dir = (metadata_base or (input_base / 'metadata')) / split
    
    # Positive-sample output paths.
    positive_audio_dir = positive_output_base / 'audio' / split
    positive_metadata_dir = positive_output_base / 'metadata' / split
    
    # Negative-sample output paths.
    neg_temporal_audio_dir = negative_output_base / 'audio' / split / 'temporal'
    neg_temporal_metadata_dir = negative_output_base / 'metadata' / split / 'temporal'
    neg_spatial_audio_dir = negative_output_base / 'audio' / split / 'spatial'
    neg_spatial_metadata_dir = negative_output_base / 'metadata' / split / 'spatial'
    
    # Create all output directories.
    positive_audio_dir.mkdir(parents=True, exist_ok=True)
    positive_metadata_dir.mkdir(parents=True, exist_ok=True)
    neg_temporal_audio_dir.mkdir(parents=True, exist_ok=True)
    neg_temporal_metadata_dir.mkdir(parents=True, exist_ok=True)
    neg_spatial_audio_dir.mkdir(parents=True, exist_ok=True)
    neg_spatial_metadata_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all ``_0.flac`` files.
    audio_files = get_audio_files_ending_with_0(audio_dir)
    
    print(f"Processing {split}: found {len(audio_files)} audio files ending in _0.flac")
    print(f"Generating {num_samples} positive samples and {num_samples * 2} negative samples")
    
    success_count = 0
    attempts = 0
    max_attempts = num_samples * 10  # Try at most ten times the target count.
    
    with tqdm(total=num_samples, desc=f"Processing {split}") as pbar:
        while success_count < num_samples and attempts < max_attempts:
            attempts += 1
            
            # Randomly select two different source files.
            if len(audio_files) < 2:
                print("Error: fewer than two source audio files are available")
                break
            
            first_audio_0, second_audio_0 = random.sample(audio_files, 2)
            
            # Find the corresponding ``_2`` files.
            first_stem_2 = first_audio_0.stem[:-1] + '2'
            second_stem_2 = second_audio_0.stem[:-1] + '2'
            
            first_audio_2 = audio_dir / f"{first_stem_2}.flac"
            second_audio_2 = audio_dir / f"{second_stem_2}.flac"
            
            # Check that all required audio files exist.
            if not all([first_audio_2.exists(), second_audio_2.exists()]):
                continue
            
            # Check that all required metadata files exist.
            metadata_files = [
                metadata_dir / f"{first_audio_0.stem}.json",
                metadata_dir / f"{first_stem_2}.json",
                metadata_dir / f"{second_audio_0.stem}.json",
                metadata_dir / f"{second_stem_2}.json",
            ]
            
            if not all(f.exists() for f in metadata_files):
                continue
            
            try:
                # ========== Positive sample: A_0 + B_2 ==========
                positive_audio_files = [first_audio_0, second_audio_2]
                positive_json_files = [
                    metadata_dir / f"{first_audio_0.stem}.json",
                    metadata_dir / f"{second_stem_2}.json",
                ]
                
                pos_audio, pos_sr = concatenate_audios(positive_audio_files)
                pos_metadata = merge_metadata(positive_json_files)
                
                pos_name = f"temporal_{success_count:06d}"
                save_audio_and_metadata(
                    pos_audio, pos_sr, pos_metadata,
                    positive_audio_dir / f"{pos_name}.flac",
                    positive_metadata_dir / f"{pos_name}.json"
                )
                
                # ========== Temporal negative: B_2 + A_0 (reversed order) ==========
                temporal_neg_audio_files = [second_audio_2, first_audio_0]
                temporal_neg_json_files = [
                    metadata_dir / f"{second_stem_2}.json",
                    metadata_dir / f"{first_audio_0.stem}.json",
                ]
                
                temp_neg_audio, temp_neg_sr = concatenate_audios(temporal_neg_audio_files)
                temp_neg_metadata = merge_metadata(temporal_neg_json_files)
                
                temp_neg_name = f"temporal_negative_{success_count:06d}"
                save_audio_and_metadata(
                    temp_neg_audio, temp_neg_sr, temp_neg_metadata,
                    neg_temporal_audio_dir / f"{temp_neg_name}.flac",
                    neg_temporal_metadata_dir / f"{temp_neg_name}.json"
                )
                
                # ========== Spatial negative: A_2 + B_0 (swapped spatial versions) ==========
                spatial_neg_audio_files = [first_audio_2, second_audio_0]
                spatial_neg_json_files = [
                    metadata_dir / f"{first_stem_2}.json",
                    metadata_dir / f"{second_audio_0.stem}.json",
                ]
                
                spat_neg_audio, spat_neg_sr = concatenate_audios(spatial_neg_audio_files)
                spat_neg_metadata = merge_metadata(spatial_neg_json_files)
                
                spat_neg_name = f"spatial_negative_{success_count:06d}"
                save_audio_and_metadata(
                    spat_neg_audio, spat_neg_sr, spat_neg_metadata,
                    neg_spatial_audio_dir / f"{spat_neg_name}.flac",
                    neg_spatial_metadata_dir / f"{spat_neg_name}.json"
                )
                
                success_count += 1
                pbar.update(1)
                
            except Exception as e:
                print(f"\nWarning: failed to process pair: {e}")
                continue
    
    print(f"\n{split} split complete:")
    print(f"  Positive samples: {success_count}")
    print(f"  Temporal negatives: {success_count}")
    print(f"  Spatial negatives: {success_count}")
    print(f"  Total attempts: {attempts}")


def main():
    """Parse command-line arguments and process the requested splits."""
    parser = argparse.ArgumentParser(
        description='Randomly combine spatialized Clotho events and create negatives.'
    )
    parser.add_argument(
        '--input-dir', type=Path, required=True,
        help='Input root containing audio/{split}.',
    )
    parser.add_argument(
        '--metadata-dir', type=Path, default=None,
        help='Optional metadata root containing metadata/{split}; defaults to input-dir/metadata.',
    )
    parser.add_argument(
        '--positive-output-dir', type=Path, required=True,
        help='Output root for positive temporal audio and metadata.',
    )
    parser.add_argument(
        '--negative-output-dir', type=Path, required=True,
        help='Output root for temporal and spatial negative samples.',
    )
    parser.add_argument(
        '--split', choices=('train', 'valid', 'test', 'all'), default='all',
        help='Split to process (default: all).',
    )
    parser.add_argument('--train-samples', type=int, default=10000)
    parser.add_argument('--valid-samples', type=int, default=3000)
    parser.add_argument('--test-samples', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if any(count < 1 for count in (args.train_samples, args.valid_samples, args.test_samples)):
        parser.error('Sample counts must be positive integers.')

    input_base = args.input_dir.expanduser()
    metadata_base = args.metadata_dir.expanduser() if args.metadata_dir else input_base / 'metadata'
    positive_output_base = args.positive_output_dir.expanduser()
    negative_output_base = args.negative_output_dir.expanduser()

    # Ensure the input path exists.
    if not input_base.exists():
        print(f"Error: input path does not exist: {input_base}")
        return
    if not metadata_base.exists():
        print(f"Error: metadata path does not exist: {metadata_base}")
        return
    
    # Process the requested splits.
    splits = ['train', 'valid', 'test'] if args.split == 'all' else [args.split]
    num_samples_per_split = {
        'train': args.train_samples,
        'valid': args.valid_samples,
        'test': args.test_samples,
    }
    
    for split in splits:
        split_audio_dir = input_base / 'audio' / split
        if split_audio_dir.exists():
            print(f"\n{'='*70}")
            print(f"Starting {split} split")
            print(f"{'='*70}")
            process_split(
                input_base,
                positive_output_base, 
                negative_output_base, 
                split, 
                num_samples=num_samples_per_split.get(split, 1000),
                seed=args.seed + ['train', 'valid', 'test'].index(split),
                metadata_base=metadata_base,
            )
        else:
            print(f"Warning: audio directory for {split} does not exist: {split_audio_dir}")
    
    print(f"\n{'='*70}")
    print("All processing complete.")
    print(f"Positive output directory: {positive_output_base}")
    print(f"Negative output directory: {negative_output_base}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
