"""
Batch preprocessing runner — loads raw .dat files, preprocesses all modalities,
and saves compressed .npz files to the processed/ folder.
"""

import argparse
from pathlib import Path

import numpy as np

from .config import DATA_DIR, NUM_SUBJECTS, OUTPUT_DIR
from .load_data import extract_trial_modalities, load_subject
from .preprocess import preprocess_subject_modalities


def save_processed_subject(subject_id: int, processed: dict, output_dir: Path) -> Path:
    """
    Serialize preprocessed signals for one subject to a .npz archive.

    Storing band-decomposed EEG separately allows feature extraction to
    access each frequency band without re-filtering.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"s{subject_id:02d}_processed.npz"

    save_dict = {
        "eeg_normalized": processed["eeg"]["normalized"],
        "gsr_normalized": processed["gsr"]["normalized"],
        "gsr_tonic": processed["gsr"]["tonic"],
        "gsr_phasic": processed["gsr"]["phasic"],
        "bvp_normalized": processed["bvp"]["normalized"],
        "bvp_bpm": processed["bvp"]["bpm"],
        "labels": processed["labels"],
    }

    # Save each EEG frequency band as a separate array
    for band_name, band_data in processed["eeg"]["bands"].items():
        save_dict[f"eeg_{band_name}"] = band_data

    # Peaks and RR intervals have variable length per trial — use object dtype
    save_dict["bvp_peaks"] = np.array(processed["bvp"]["peaks"], dtype=object)
    save_dict["bvp_rr_intervals"] = np.array(processed["bvp"]["rr_intervals"], dtype=object)

    np.savez_compressed(out_path, **save_dict)
    return out_path


def process_subject(subject_id: int, data_dir: Path, output_dir: Path) -> dict:
    """Load, preprocess, and save a single subject. Returns a summary dict."""
    subject = load_subject(subject_id, data_dir)
    modalities = extract_trial_modalities(subject)
    processed = preprocess_subject_modalities(modalities)
    out_path = save_processed_subject(subject_id, processed, output_dir)

    return {
        "subject_id": subject_id,
        "output_path": str(out_path),
        "n_trials": processed["labels"].shape[0],
        "eeg_shape": processed["eeg"]["normalized"].shape,
        "mean_bpm": float(np.nanmean(processed["bvp"]["bpm"])),
    }


def process_all_subjects(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    subject_ids: list[int] | None = None,
) -> list[dict]:
    """Iterate over subjects and preprocess each one."""
    if subject_ids is None:
        subject_ids = list(range(1, NUM_SUBJECTS + 1))

    summaries = []
    for sid in subject_ids:
        print(f"Processing subject {sid:02d}...")
        summary = process_subject(sid, data_dir, output_dir)
        summaries.append(summary)
        print(
            f"  -> saved {summary['output_path']} | "
            f"EEG {summary['eeg_shape']} | mean BPM {summary['mean_bpm']:.1f}"
        )

    return summaries


def main():
    parser = argparse.ArgumentParser(description="Preprocess DEAP multimodal data")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    args = parser.parse_args()

    process_all_subjects(args.data_dir, args.output_dir, args.subjects)
    print(f"\nDone. Processed files saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
