"""
Feature extraction from preprocessed multimodal signals.

Converts cleaned EEG, GSR, and BVP time-series into fixed-length numerical
feature vectors suitable for machine-learning and multimodal fusion.

Feature groups
--------------
EEG  → band power, engagement index, frontal alpha asymmetry
GSR  → tonic level/slope, phasic SCR count and amplitude
BVP  → heart rate, HRV (RMSSD, SDNN), RR statistics
"""

import numpy as np
from scipy.signal import find_peaks

from .config import (
    EEG_F3_INDEX,
    EEG_F4_INDEX,
    FS,
    GSR_SCR_MIN_DISTANCE_SEC,
    GSR_SCR_PROMINENCE,
)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _band_power(signal: np.ndarray) -> float:
    """
    Compute mean band power as the average squared amplitude over time.

    For a band-limited signal x(t):  power = mean(x²)
    This is a standard time-domain proxy for spectral energy.
    """
    return float(np.mean(signal ** 2))


def _safe_log_ratio(a: float, b: float, eps: float = 1e-8) -> float:
    """Log-ratio used in alpha asymmetry: log(a) - log(b), with epsilon guard."""
    return float(np.log(a + eps) - np.log(b + eps))


def _linear_slope(signal: np.ndarray) -> float:
    """
    Fit a first-degree polynomial to the signal and return the slope.

    Used for SCL slope — a rising tonic GSR indicates increasing arousal.
    """
    t = np.arange(len(signal))
    coeffs = np.polyfit(t, signal, deg=1)
    return float(coeffs[0])


def _hrv_rmssd(rr_intervals: np.ndarray) -> float:
    """
    Root Mean Square of Successive Differences — parasympathetic HRV marker.

    Higher RMSSD generally indicates greater vagal tone / lower stress.
  Returns NaN if fewer than 2 RR intervals are available.
    """
    if len(rr_intervals) < 2:
        return np.nan
    diff_rr = np.diff(rr_intervals)
    return float(np.sqrt(np.mean(diff_rr ** 2)))


def _hrv_sdnn(rr_intervals: np.ndarray) -> float:
    """
    Standard deviation of NN (normal-to-normal) intervals — overall HRV.

    Reflects combined sympathetic and parasympathetic influence.
    """
    if len(rr_intervals) < 2:
        return np.nan
    return float(np.std(rr_intervals, ddof=1))


# ---------------------------------------------------------------------------
# Per-modality feature extractors
# ---------------------------------------------------------------------------

def extract_eeg_features(processed_eeg: dict) -> np.ndarray:
    """
    Extract EEG features for all trials in one subject.

    Features per trial (13 total)
    ---------------------------
    Band power (4):  mean power across all 32 channels for theta, alpha, beta, gamma
    Band std   (4):  std of per-channel band power — spatial variability
    Engagement (1):  beta / (alpha + theta) — cognitive workload proxy
    Alpha asym (1):  log(F4_alpha) - log(F3_alpha) — emotional valence proxy
    Broad power(1):  mean squared amplitude of normalized broad-band EEG
    Broad std  (1):  temporal std of channel-averaged normalized EEG
    Alpha/beta (1):  alpha_power / beta_power ratio

    Parameters
    ----------
    processed_eeg : dict
        Must contain 'normalized' and 'bands' keys from preprocess_eeg().

    Returns
    -------
    ndarray, shape (n_trials, 13)
    """
    bands = processed_eeg["bands"]
    normalized = processed_eeg["normalized"]
    n_trials = normalized.shape[0]
    features = []

    for trial_idx in range(n_trials):
        trial_feats = []

        # --- Per-band spatial statistics ---
        channel_powers = {}
        for band_name, band_data in bands.items():
            # Per-channel power for this trial
            ch_powers = np.mean(band_data[trial_idx] ** 2, axis=-1)  # shape (32,)
            channel_powers[band_name] = ch_powers
            trial_feats.append(float(np.mean(ch_powers)))  # mean band power
            trial_feats.append(float(np.std(ch_powers)))   # spatial variability

        # --- Engagement index: beta / (alpha + theta) ---
        alpha_p = np.mean(channel_powers["alpha"])
        beta_p = np.mean(channel_powers["beta"])
        theta_p = np.mean(channel_powers["theta"])
        engagement = beta_p / (alpha_p + theta_p + 1e-8)
        trial_feats.append(float(engagement))

        # --- Frontal alpha asymmetry: F4 - F3 (right minus left) ---
        f3_alpha = _band_power(bands["alpha"][trial_idx, EEG_F3_INDEX])
        f4_alpha = _band_power(bands["alpha"][trial_idx, EEG_F4_INDEX])
        trial_feats.append(_safe_log_ratio(f4_alpha, f3_alpha))

        # --- Broad-band temporal statistics (channel-averaged) ---
        avg_signal = np.mean(normalized[trial_idx], axis=0)
        trial_feats.append(float(np.mean(avg_signal ** 2)))
        trial_feats.append(float(np.std(avg_signal)))

        # --- Alpha/beta ratio ---
        trial_feats.append(float(alpha_p / (beta_p + 1e-8)))

        features.append(trial_feats)

    return np.array(features, dtype=np.float64)


def extract_gsr_features(processed_gsr: dict) -> np.ndarray:
    """
    Extract GSR features for all trials in one subject.

    Features per trial (7 total)
    --------------------------
    scl_mean          : mean tonic (SCL) level — sustained arousal
    scl_slope         : linear slope of tonic — rising = increasing arousal
    scl_std           : variability of tonic level
    scr_count         : number of phasic peaks (SCR events)
    scr_mean_amplitude: mean amplitude of SCR peaks
    scr_sum_amplitude : total SCR energy — cumulative phasic response
    gsr_range         : peak-to-peak range of normalized GSR

    Parameters
    ----------
    processed_gsr : dict
        Must contain 'normalized', 'tonic', 'phasic' from preprocess_gsr().

    Returns
    -------
    ndarray, shape (n_trials, 7)
    """
    tonic = processed_gsr["tonic"]
    phasic = processed_gsr["phasic"]
    normalized = processed_gsr["normalized"]
    n_trials = tonic.shape[0]
    features = []

    min_distance = int(GSR_SCR_MIN_DISTANCE_SEC * FS)

    for trial_idx in range(n_trials):
        tonic_trial = tonic[trial_idx]
        phasic_trial = phasic[trial_idx]

        # Tonic (SCL) statistics — slow arousal level
        scl_mean = float(np.mean(tonic_trial))
        scl_slope = _linear_slope(tonic_trial)
        scl_std = float(np.std(tonic_trial))

        # Phasic (SCR) peak detection — event-related arousal responses
        scr_peaks, scr_props = find_peaks(
            phasic_trial,
            distance=min_distance,
            prominence=GSR_SCR_PROMINENCE,
        )
        scr_count = len(scr_peaks)

        if scr_count > 0:
            amplitudes = scr_props["prominences"]
            scr_mean_amp = float(np.mean(amplitudes))
            scr_sum_amp = float(np.sum(amplitudes))
        else:
            scr_mean_amp = 0.0
            scr_sum_amp = 0.0

        gsr_range = float(np.ptp(normalized[trial_idx]))  # peak-to-peak

        features.append([
            scl_mean, scl_slope, scl_std,
            scr_count, scr_mean_amp, scr_sum_amp,
            gsr_range,
        ])

    return np.array(features, dtype=np.float64)


def extract_bvp_features(processed_bvp: dict) -> np.ndarray:
    """
    Extract cardiovascular features for all trials in one subject.

    Features per trial (6 total)
    --------------------------
    bpm       : average heart rate (beats per minute)
    mean_rr   : mean RR interval (seconds)
    rmssd     : HRV — root mean square of successive RR differences
    sdnn      : HRV — standard deviation of RR intervals
    rr_range  : max - min RR interval (autonomic flexibility proxy)
    n_beats   : number of detected heartbeats (signal quality check)

    Parameters
    ----------
    processed_bvp : dict
        Must contain 'bpm', 'rr_intervals', 'peaks' from preprocess_bvp().

    Returns
    -------
    ndarray, shape (n_trials, 6)
    """
    bpm = processed_bvp["bpm"]
    rr_list = processed_bvp["rr_intervals"]
    peaks_list = processed_bvp["peaks"]
    n_trials = len(bpm)
    features = []

    for trial_idx in range(n_trials):
        rr = rr_list[trial_idx]
        trial_bpm = bpm[trial_idx]
        n_beats = len(peaks_list[trial_idx])

        if len(rr) >= 1:
            mean_rr = float(np.mean(rr))
            rr_range = float(np.ptp(rr)) if len(rr) >= 2 else 0.0
        else:
            mean_rr = np.nan
            rr_range = np.nan

        features.append([
            trial_bpm,
            mean_rr,
            _hrv_rmssd(rr),
            _hrv_sdnn(rr),
            rr_range,
            float(n_beats),
        ])

    return np.array(features, dtype=np.float64)


# ---------------------------------------------------------------------------
# Feature names (for interpretability and documentation)
# ---------------------------------------------------------------------------

EEG_FEATURE_NAMES = [
    "theta_power_mean", "theta_power_std",
    "alpha_power_mean", "alpha_power_std",
    "beta_power_mean", "beta_power_std",
    "gamma_power_mean", "gamma_power_std",
    "engagement_index",
    "alpha_asymmetry_f4_f3",
    "broad_power", "broad_std",
    "alpha_beta_ratio",
]

GSR_FEATURE_NAMES = [
    "scl_mean", "scl_slope", "scl_std",
    "scr_count", "scr_mean_amplitude", "scr_sum_amplitude",
    "gsr_range",
]

BVP_FEATURE_NAMES = [
    "bpm", "mean_rr", "rmssd", "sdnn", "rr_range", "n_beats",
]

ALL_FEATURE_NAMES = (
    [f"eeg_{n}" for n in EEG_FEATURE_NAMES]
    + [f"gsr_{n}" for n in GSR_FEATURE_NAMES]
    + [f"bvp_{n}" for n in BVP_FEATURE_NAMES]
)


def extract_all_features(processed: dict) -> dict:
    """
    Extract features from all three modalities for one subject.

    Parameters
    ----------
    processed : dict
        Output of preprocess_subject_modalities() or loaded .npz contents.

    Returns
    -------
    dict
        'eeg'    : (n_trials, 13)
        'gsr'    : (n_trials, 7)
        'bvp'    : (n_trials, 6)
        'fused'  : (n_trials, 26) — concatenated feature vector
        'labels' : (n_trials, 4)
        'feature_names' : list of 26 feature name strings
    """
    eeg_feats = extract_eeg_features(processed["eeg"])
    gsr_feats = extract_gsr_features(processed["gsr"])
    bvp_feats = extract_bvp_features(processed["bvp"])

    fused = np.hstack([eeg_feats, gsr_feats, bvp_feats])

    return {
        "eeg": eeg_feats,
        "gsr": gsr_feats,
        "bvp": bvp_feats,
        "fused": fused,
        "labels": processed["labels"],
        "feature_names": ALL_FEATURE_NAMES,
    }
