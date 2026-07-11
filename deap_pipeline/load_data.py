"""
Data loading utilities for raw DEAP subject files (.dat).

Each .dat file is a pickled dictionary with keys:
  - 'data'   : shape (40 trials, 40 channels, 8064 samples)
  - 'labels' : shape (40 trials, 4) — [valence, arousal, dominance, liking]

This module handles I/O only. All signal cleaning happens in preprocess.py.
"""

import pickle
from pathlib import Path

import numpy as np

from .config import BASELINE_SAMPLES, BVP_CHANNEL, DATA_DIR, EEG_CHANNELS, GSR_CHANNEL


def load_subject(subject_id: int, data_dir: Path = DATA_DIR) -> dict:
    """
    Load one participant's pickled DEAP file.

    Parameters
    ----------
    subject_id : int
        Participant number (1–32).
    data_dir : Path
        Folder containing s01.dat … s32.dat.

    Returns
    -------
    dict
        Raw subject dictionary with 'data' and 'labels' arrays.
    """
    path = data_dir / f"s{subject_id:02d}.dat"
    if not path.exists():
        raise FileNotFoundError(f"Subject file not found: {path}")

    # latin1 encoding is required — files were pickled in Python 2 era
    with open(path, "rb") as f:
        subject = pickle.load(f, encoding="latin1")

    return subject


def extract_trial_modalities(subject: dict) -> dict:
    """
    Slice out EEG, GSR, and BVP trials and discard the 3-second baseline.

    The baseline period (samples 0–383) is a pre-stimulus resting window.
    We keep only the 60-second stimulus window (samples 384–8063) for analysis.

    Parameters
    ----------
    subject : dict
        Output of load_subject().

    Returns
    -------
    dict
        Keys: 'eeg', 'gsr', 'bvp', 'labels'
        Shapes:
          eeg    → (40, 32, 7680)
          gsr    → (40, 7680)
          bvp    → (40, 7680)
          labels → (40, 4)
    """
    # Drop first BASELINE_SAMPLES along the time axis
    data = subject["data"][:, :, BASELINE_SAMPLES:]
    labels = subject["labels"]

    return {
        "eeg": data[:, EEG_CHANNELS, :].astype(np.float64),
        "gsr": data[:, GSR_CHANNEL, :].astype(np.float64),
        "bvp": data[:, BVP_CHANNEL, :].astype(np.float64),
        "labels": labels.astype(np.float64),
    }
