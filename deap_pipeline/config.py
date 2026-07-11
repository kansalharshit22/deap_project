"""
Global configuration for the DEAP multimodal pipeline.

All sampling rates, channel indices, filter parameters, and file paths
are centralized here so preprocessing, feature extraction, and fusion
use identical constants.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Sampling and segmentation
# ---------------------------------------------------------------------------
FS = 128  # DEAP preprocessed data is downsampled to 128 Hz
BASELINE_SAMPLES = 384  # First 3 seconds (3 * 128) — pre-stimulus baseline
STIMULUS_SAMPLES = 7680  # Remaining 60 seconds (60 * 128) — analysis window

# ---------------------------------------------------------------------------
# Channel indices in the 40-channel DEAP array (0-based)
# ---------------------------------------------------------------------------
EEG_CHANNELS = slice(0, 32)  # Channels 0–31: EEG electrodes (10–20 layout)
GSR_CHANNEL = 36  # Channel 36: galvanic skin response (skin conductance, Ohms)
BVP_CHANNEL = 38  # Channel 38: blood volume pulse (plethysmograph → heart rate)

# EEG electrode indices used for asymmetry / engagement heuristics (Geneva order)
EEG_F3_INDEX = 2  # Left frontal — used in alpha asymmetry
EEG_F4_INDEX = 18  # Right frontal — used in alpha asymmetry

# ---------------------------------------------------------------------------
# Frequency bands for EEG decomposition (Hz)
# ---------------------------------------------------------------------------
EEG_BANDS = {
    "theta": (4.0, 8.0),  # Associated with drowsiness, memory encoding
    "alpha": (8.0, 13.0),  # Associated with relaxed wakefulness, idling
    "beta": (13.0, 30.0),  # Associated with active thinking, concentration
    "gamma": (30.0, 45.0),  # Associated with high-level cognitive binding
}

# ---------------------------------------------------------------------------
# Butterworth filter cutoffs (Hz)
# ---------------------------------------------------------------------------
EEG_BANDPASS = (4.0, 45.0)  # Broad EEG bandpass — removes DC drift and high noise
GSR_LOWPASS = 1.0  # GSR changes slowly; suppresses high-frequency noise
BVP_BANDPASS = (0.5, 8.0)  # Typical heart-rate band for plethysmograph
GSR_TONIC_CUTOFF = 0.05  # Very-low-frequency cutoff for tonic SCL extraction

# ---------------------------------------------------------------------------
# BVP peak-detection parameters
# ---------------------------------------------------------------------------
BVP_MIN_PEAK_DISTANCE_SEC = 0.4  # Minimum 0.4 s between beats (~150 BPM max)
BVP_PEAK_PROMINENCE = 0.5  # Minimum peak prominence on z-scored BVP signal

# ---------------------------------------------------------------------------
# GSR phasic (SCR) peak-detection — applied on phasic component
# ---------------------------------------------------------------------------
GSR_SCR_MIN_DISTANCE_SEC = 1.0  # SCR events are typically ≥1 s apart
GSR_SCR_PROMINENCE = 0.1  # Prominence threshold on z-scored phasic GSR

# ---------------------------------------------------------------------------
# Fusion / classification defaults
# ---------------------------------------------------------------------------
# Primary target for demonstration: arousal (column index 1 in labels array)
AROUSAL_LABEL_INDEX = 1
AROUSAL_THRESHOLD = 5.0  # Ratings > 5 → "high arousal" (binary classification)
DECISION_THRESHOLD = 0.5  # Default; tuned per fold on training data when enabled

# ---------------------------------------------------------------------------
# Deep learning fusion — temporal windowing
# ---------------------------------------------------------------------------
DL_WINDOW_SIZE = 128  # 1 second at 128 Hz
DL_N_WINDOWS = 60  # 60 one-second windows per 60 s trial
DL_EEG_INPUT_DIM = 32
DL_GSR_INPUT_DIM = 1
DL_BVP_INPUT_DIM = 1
DL_EEG_HIDDEN = 64
DL_PERIPH_HIDDEN = 32  # GSR and BVP encoder hidden size
DL_NUM_LAYERS = 1
DL_DROPOUT = 0.3
DL_EPOCHS = 30
DL_BATCH_SIZE = 32
DL_LEARNING_RATE = 1e-3
DL_PATIENCE = 5  # early stopping patience (epochs)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_preprocessed_python"  # Raw DEAP .dat files
OUTPUT_DIR = PROJECT_ROOT / "processed"  # Preprocessed .npz per subject
FEATURES_DIR = PROJECT_ROOT / "features"  # Extracted feature matrices
FUSION_DIR = PROJECT_ROOT / "fusion_results"  # Model outputs and metrics
NUM_SUBJECTS = 32
