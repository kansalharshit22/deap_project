"""
Signal-level preprocessing for EEG, GSR, and BVP modalities.

Each function accepts trial-wise arrays and returns cleaned signals ready
for feature extraction. Filtering uses zero-phase Butterworth filters
(filtfilt) to avoid phase distortion in downstream analysis.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .config import (
    BVP_BANDPASS,
    BVP_MIN_PEAK_DISTANCE_SEC,
    BVP_PEAK_PROMINENCE,
    EEG_BANDPASS,
    EEG_BANDS,
    FS,
    GSR_LOWPASS,
    GSR_TONIC_CUTOFF,
)


def _butter_filter(
    data: np.ndarray,
    cutoff,
    btype: str,
    fs: float = FS,
    order: int = 4,
    axis: int = -1,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth filter.

  Zero-phase filtering (filtfilt) runs the filter forward and backward,
  eliminating phase shift — important for aligning EEG/GSR/BVP events in time.
    """
    nyq = fs / 2.0  # Nyquist frequency

    if btype in ("bandpass", "bandstop"):
        low, high = cutoff
        wn = [low / nyq, high / nyq]
    else:
        wn = cutoff / nyq

    b, a = butter(order, wn, btype=btype)
    return filtfilt(b, a, data, axis=axis)


def _zscore(data: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """
    Per-channel (or per-trial) z-score normalization.

    Centers each signal to zero mean and unit variance along `axis`,
    making features comparable across subjects and trials.
    """
    mean = np.mean(data, axis=axis, keepdims=True)
    std = np.std(data, axis=axis, keepdims=True)
    return (data - mean) / (std + eps)


def preprocess_eeg(eeg: np.ndarray) -> dict:
    """
    EEG preprocessing pipeline.

    Steps
    -----
    1. DC offset removal   — subtract per-channel mean (removes slow drift)
    2. Bandpass 4–45 Hz    — retains cognitively relevant EEG frequencies
    3. Z-score normalization — per channel, per trial
    4. Band decomposition  — isolate theta, alpha, beta, gamma sub-bands

    Parameters
    ----------
    eeg : ndarray, shape (n_trials, 32, n_samples)

    Returns
    -------
    dict
        'normalized' : z-scored broad-band EEG
        'bands'      : dict of band-limited signals per frequency band
    """
    # Step 1: remove DC offset independently for each channel and trial
    eeg = eeg - np.mean(eeg, axis=-1, keepdims=True)

    # Step 2: broad bandpass — removes movement artifacts below 4 Hz
    # and muscle / line noise above 45 Hz
    eeg_filtered = _butter_filter(eeg, EEG_BANDPASS, btype="bandpass", axis=-1)

    # Step 3: z-score so each channel has comparable amplitude across trials
    eeg_normalized = _zscore(eeg_filtered, axis=-1)

    # Step 4: decompose into canonical frequency bands for feature extraction
    bands = {}
    for name, band_range in EEG_BANDS.items():
        bands[name] = _butter_filter(eeg_filtered, band_range, btype="bandpass", axis=-1)

    return {"normalized": eeg_normalized, "bands": bands}


def preprocess_gsr(gsr: np.ndarray) -> dict:
    """
    GSR (galvanic skin response) preprocessing pipeline.

    Steps
    -----
    1. Low-pass 1 Hz        — GSR is a slow signal; removes high-freq noise
    2. Z-score normalization  — per trial
    3. Tonic / phasic split   — separates slow SCL from fast SCR deflections

    Tonic (SCL)  : very-low-frequency skin conductance level — sustained arousal
    Phasic (SCR) : rapid skin conductance responses — event-related arousal

    Parameters
    ----------
    gsr : ndarray, shape (n_trials, n_samples)

    Returns
    -------
    dict with keys: normalized, tonic, phasic
    """
    # Reshape to 3-D so filtering always runs along the time axis
    gsr_3d = gsr[:, np.newaxis, :]

    # Step 1: low-pass at 1 Hz — smooths the conductance trace
    gsr_filtered = _butter_filter(gsr_3d, GSR_LOWPASS, btype="lowpass", axis=-1)
    gsr_filtered = gsr_filtered[:, 0, :]

    # Step 2: z-score normalization per trial
    gsr_normalized = _zscore(gsr_filtered, axis=-1)

    # Step 3a: tonic component — very slow changes in baseline conductance (SCL)
    tonic = _butter_filter(
        gsr_filtered[:, np.newaxis, :],
        GSR_TONIC_CUTOFF,
        btype="lowpass",
        axis=-1,
    )[:, 0, :]

    # Step 3b: phasic component — fast deflections on top of tonic level (SCR)
    phasic = gsr_filtered - tonic

    return {
        "normalized": gsr_normalized,
        "tonic": tonic,
        "phasic": phasic,
    }


def preprocess_bvp(bvp: np.ndarray) -> dict:
    """
    BVP (blood volume pulse) preprocessing and cardiovascular metric extraction.

    Steps
    -----
    1. Bandpass 0.5–8 Hz  — isolates pulse waveform, removes baseline wander
    2. Z-score normalization — per trial
    3. Peak detection        — identifies individual heartbeats
    4. RR intervals & BPM    — derived cardiovascular metrics

    Parameters
    ----------
    bvp : ndarray, shape (n_trials, n_samples)

    Returns
    -------
    dict with keys: normalized, peaks, rr_intervals, bpm
    """
    bvp_3d = bvp[:, np.newaxis, :]

    # Step 1: bandpass to retain only the pulse frequency range
    bvp_filtered = _butter_filter(bvp_3d, BVP_BANDPASS, btype="bandpass", axis=-1)
    bvp_filtered = bvp_filtered[:, 0, :]

    # Step 2: z-score per trial for consistent peak-detection thresholds
    bvp_normalized = _zscore(bvp_filtered, axis=-1)

    # Step 3 & 4: detect heartbeat peaks and compute timing metrics
    min_distance = int(BVP_MIN_PEAK_DISTANCE_SEC * FS)
    all_peaks = []
    all_rr = []
    all_bpm = []

    for trial_signal in bvp_normalized:
        # Prominence-based peak detection — robust to baseline shifts
        peaks, _ = find_peaks(
            trial_signal,
            distance=min_distance,
            prominence=BVP_PEAK_PROMINENCE,
        )
        all_peaks.append(peaks)

        if len(peaks) >= 2:
            # RR interval = time between consecutive beats (seconds)
            rr = np.diff(peaks) / FS
            bpm = 60.0 / np.mean(rr)
        else:
            rr = np.array([], dtype=np.float64)
            bpm = np.nan  # insufficient peaks — mark as missing

        all_rr.append(rr)
        all_bpm.append(bpm)

    return {
        "normalized": bvp_normalized,
        "peaks": all_peaks,
        "rr_intervals": all_rr,
        "bpm": np.array(all_bpm, dtype=np.float64),
    }


def preprocess_subject_modalities(modalities: dict) -> dict:
    """
    Run the full multimodal preprocessing chain on one subject's trials.

    Parameters
    ----------
    modalities : dict
        Output of extract_trial_modalities().

    Returns
    -------
    dict
        Nested structure with preprocessed EEG, GSR, BVP, and original labels.
    """
    eeg_out = preprocess_eeg(modalities["eeg"])
    gsr_out = preprocess_gsr(modalities["gsr"])
    bvp_out = preprocess_bvp(modalities["bvp"])

    return {
        "eeg": eeg_out,
        "gsr": gsr_out,
        "bvp": bvp_out,
        "labels": modalities["labels"],
    }
