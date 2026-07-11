"""
Multimodal fusion model for EEG + GSR + BVP features.

Architecture: Hierarchical Late Fusion
--------------------------------------
Stage 1 — Modality-specific encoding
  Each modality's feature vector is independently standardized (z-score).

Stage 2 — Modality-level classifiers (optional intermediate fusion)
  Separate logistic regression models are trained on EEG, GSR, and BVP
  features to produce per-modality arousal probability estimates.

Stage 3 — Late fusion
  The three modality probability scores are concatenated with the full
  fused feature vector and passed to a meta-classifier (Random Forest)
  that learns cross-modal interactions for the final prediction.

Evaluation: Leave-One-Subject-Out (LOSO) cross-validation
  Ensures the model generalizes to unseen participants — critical for
  physiological data where inter-subject variability is high.
"""

from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    AROUSAL_LABEL_INDEX,
    AROUSAL_THRESHOLD,
    FEATURES_DIR,
    FUSION_DIR,
    NUM_SUBJECTS,
    OUTPUT_DIR,
)
from .feature_extraction import extract_all_features
from .preprocess import preprocess_subject_modalities
from .load_data import extract_trial_modalities, load_subject


# ---------------------------------------------------------------------------
# Label construction
# ---------------------------------------------------------------------------

def make_binary_labels(
    labels: np.ndarray,
    label_index: int = AROUSAL_LABEL_INDEX,
    threshold: float = AROUSAL_THRESHOLD,
) -> np.ndarray:
    """
    Convert continuous self-report ratings (1–9) to binary class labels.

    Default target: arousal > 5 → class 1 (high arousal / stress proxy).
    This maps to the affective dimension of the interview framework.
    """
    return (labels[:, label_index] > threshold).astype(int)


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

def build_dataset_from_processed(
    processed_dir: Path = OUTPUT_DIR,
    subject_ids: list[int] | None = None,
    features_dir: Path = FEATURES_DIR,
    force_rebuild: bool = False,
) -> dict:
    """
    Load preprocessed .npz files (or recompute) and build a full dataset.

    Uses cached features/multimodal_features.npz when available to avoid
    loading large band arrays for all 32 subjects at once.

    Returns
    -------
    dict with keys:
        X_eeg, X_gsr, X_bvp, X_fused — feature matrices
        y          — binary labels
        groups     — subject ID per trial (for LOSO CV)
        feature_names, subject_ids
    """
    if subject_ids is None:
        subject_ids = list(range(1, NUM_SUBJECTS + 1))

    cache_path = features_dir / "multimodal_features.npz"
    if not force_rebuild and cache_path.exists() and len(subject_ids) == NUM_SUBJECTS:
        cached = np.load(cache_path, allow_pickle=True)
        cached_subjects = set(cached["groups"].tolist())
        if cached_subjects == set(subject_ids):
            return {
                "X_eeg": cached["X_eeg"],
                "X_gsr": cached["X_gsr"],
                "X_bvp": cached["X_bvp"],
                "X_fused": cached["X_fused"],
                "y": cached["y"],
                "groups": cached["groups"],
                "feature_names": list(cached["feature_names"]),
                "subject_ids": subject_ids,
            }

    all_eeg, all_gsr, all_bvp, all_fused = [], [], [], []
    all_labels, all_groups = [], []
    feature_names = None

    for sid in subject_ids:
        npz_path = processed_dir / f"s{sid:02d}_processed.npz"

        if npz_path.exists():
            # Load one subject at a time to limit peak memory usage
            npz = np.load(npz_path, allow_pickle=True)
            processed = {
                "eeg": {
                    "normalized": npz["eeg_normalized"],
                    "bands": {
                        b: npz[f"eeg_{b}"] for b in ["theta", "alpha", "beta", "gamma"]
                    },
                },
                "gsr": {
                    "normalized": npz["gsr_normalized"],
                    "tonic": npz["gsr_tonic"],
                    "phasic": npz["gsr_phasic"],
                },
                "bvp": {
                    "normalized": npz["bvp_normalized"],
                    "bpm": npz["bvp_bpm"],
                    "rr_intervals": list(npz["bvp_rr_intervals"]),
                    "peaks": list(npz["bvp_peaks"]),
                },
                "labels": npz["labels"],
            }
            npz.close()
        else:
            subject = load_subject(sid)
            modalities = extract_trial_modalities(subject)
            processed = preprocess_subject_modalities(modalities)

        feats = extract_all_features(processed)
        feature_names = feats["feature_names"]

        n_trials = feats["fused"].shape[0]
        all_eeg.append(feats["eeg"])
        all_gsr.append(feats["gsr"])
        all_bvp.append(feats["bvp"])
        all_fused.append(feats["fused"])
        all_labels.append(feats["labels"])
        all_groups.extend([sid] * n_trials)

        del processed, feats  # free band arrays before next subject

    return {
        "X_eeg": np.vstack(all_eeg),
        "X_gsr": np.vstack(all_gsr),
        "X_bvp": np.vstack(all_bvp),
        "X_fused": np.vstack(all_fused),
        "y": make_binary_labels(np.vstack(all_labels)),
        "groups": np.array(all_groups),
        "feature_names": feature_names,
        "subject_ids": subject_ids,
    }


# ---------------------------------------------------------------------------
# Fusion model
# ---------------------------------------------------------------------------

class HierarchicalLateFusionModel:
    """
    Hierarchical late-fusion classifier for multimodal physiological data.

    Pipeline per fold
    -----------------
    1. Impute missing values (NaN from failed peak detection)
    2. Standardize features per modality
    3. Train modality-specific logistic regressions → P(arousal | modality)
    4. Concatenate [P_eeg, P_gsr, P_bvp, X_fused] → meta Random Forest
    5. Predict final arousal class

    This design lets each modality contribute both:
      - a direct probabilistic vote (modality-level classifiers)
      - raw features for the meta-learner to discover cross-modal patterns
    """

    def __init__(self):
        # Separate imputers per modality — each has a different feature dimension
        self.imputer_eeg = SimpleImputer(strategy="median")
        self.imputer_gsr = SimpleImputer(strategy="median")
        self.imputer_bvp = SimpleImputer(strategy="median")
        self.imputer_meta = SimpleImputer(strategy="median")

        # Per-modality scalers — fit only on training fold to prevent leakage
        self.scaler_eeg = StandardScaler()
        self.scaler_gsr = StandardScaler()
        self.scaler_bvp = StandardScaler()
        self.scaler_meta = StandardScaler()

        # Stage 2: modality-level classifiers (balanced for class imbalance)
        lr_kwargs = dict(max_iter=1000, random_state=42, class_weight="balanced")
        self.clf_eeg = LogisticRegression(**lr_kwargs)
        self.clf_gsr = LogisticRegression(**lr_kwargs)
        self.clf_bvp = LogisticRegression(**lr_kwargs)

        # Stage 3: meta-classifier — logistic regression often more stable than RF here
        self.meta_clf = LogisticRegression(**lr_kwargs)

        # Decision threshold tuned on training fold (default 0.5 until fit)
        self.threshold_ = 0.5

    def _prepare_modality(
        self,
        X: np.ndarray,
        imputer: SimpleImputer,
        scaler: StandardScaler,
        fit: bool,
    ):
        """Impute NaNs then scale a single modality's feature matrix."""
        X_imp = imputer.fit_transform(X) if fit else imputer.transform(X)
        if fit:
            return scaler.fit_transform(X_imp)
        return scaler.transform(X_imp)

    def fit(self, X_eeg, X_gsr, X_bvp, X_fused, y):
        """
        Fit all modality classifiers and the meta-classifier.

        Parameters
        ----------
        X_eeg, X_gsr, X_bvp : ndarray — per-modality feature matrices
        X_fused             : ndarray — concatenated features (n_samples, 26)
        y                   : ndarray — binary labels
        """
        # --- Stage 1: impute missing values and scale each modality independently ---
        X_eeg_s = self._prepare_modality(X_eeg, self.imputer_eeg, self.scaler_eeg, fit=True)
        X_gsr_s = self._prepare_modality(X_gsr, self.imputer_gsr, self.scaler_gsr, fit=True)
        X_bvp_s = self._prepare_modality(X_bvp, self.imputer_bvp, self.scaler_bvp, fit=True)
        X_fused_s = self._prepare_modality(X_fused, self.imputer_meta, self.scaler_meta, fit=True)

        # --- Stage 2: train modality-level classifiers ---
        self.clf_eeg.fit(X_eeg_s, y)
        self.clf_gsr.fit(X_gsr_s, y)
        self.clf_bvp.fit(X_bvp_s, y)

        # Get probability scores from each modality classifier
        p_eeg = self.clf_eeg.predict_proba(X_eeg_s)[:, 1:2]
        p_gsr = self.clf_gsr.predict_proba(X_gsr_s)[:, 1:2]
        p_bvp = self.clf_bvp.predict_proba(X_bvp_s)[:, 1:2]

        # --- Stage 3: stack modality probabilities + full feature vector ---
        meta_features = np.hstack([p_eeg, p_gsr, p_bvp, X_fused_s])
        self.meta_clf.fit(meta_features, y)

        # Tune decision threshold on training fold to improve minority-class recall
        train_proba = self.meta_clf.predict_proba(meta_features)[:, 1]
        self.threshold_ = self._tune_threshold(y, train_proba)

    @staticmethod
    def _tune_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
        """Pick threshold that maximizes F1 on training predictions."""
        best_t, best_f1 = 0.5, -1.0
        for t in np.arange(0.25, 0.75, 0.05):
            preds = (proba >= t).astype(int)
            f1 = f1_score(y_true, preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        return best_t

    def predict(self, X_eeg, X_gsr, X_bvp, X_fused) -> np.ndarray:
        """Predict binary class labels using the tuned threshold."""
        proba = self.predict_proba(X_eeg, X_gsr, X_bvp, X_fused)
        return (proba[:, 1] >= self.threshold_).astype(int)

    def predict_proba(self, X_eeg, X_gsr, X_bvp, X_fused) -> np.ndarray:
        """Predict class probabilities from the meta-classifier."""
        X_eeg_s = self._prepare_modality(X_eeg, self.imputer_eeg, self.scaler_eeg, fit=False)
        X_gsr_s = self._prepare_modality(X_gsr, self.imputer_gsr, self.scaler_gsr, fit=False)
        X_bvp_s = self._prepare_modality(X_bvp, self.imputer_bvp, self.scaler_bvp, fit=False)
        X_fused_s = self._prepare_modality(X_fused, self.imputer_meta, self.scaler_meta, fit=False)

        p_eeg = self.clf_eeg.predict_proba(X_eeg_s)[:, 1:2]
        p_gsr = self.clf_gsr.predict_proba(X_gsr_s)[:, 1:2]
        p_bvp = self.clf_bvp.predict_proba(X_bvp_s)[:, 1:2]

        meta_features = np.hstack([p_eeg, p_gsr, p_bvp, X_fused_s])
        return self.meta_clf.predict_proba(meta_features)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_loso(
    dataset: dict,
    verbose: bool = True,
) -> dict:
    """
    Leave-One-Subject-Out cross-validation of the fusion model.

    Each fold holds out one participant entirely, trains on the remaining
    31 subjects, and evaluates on the held-out subject's 40 trials.

    Returns
    -------
    dict with accuracy, f1, auc, per-fold results, and predictions.
    """
    logo = LeaveOneGroupOut()
    groups = dataset["groups"]
    y_all = dataset["y"]

    all_preds = np.zeros_like(y_all)
    all_proba = np.zeros(len(y_all))
    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(dataset["X_fused"], y_all, groups)):
        test_subject = groups[test_idx[0]]
        model = HierarchicalLateFusionModel()

        model.fit(
            dataset["X_eeg"][train_idx],
            dataset["X_gsr"][train_idx],
            dataset["X_bvp"][train_idx],
            dataset["X_fused"][train_idx],
            y_all[train_idx],
        )

        proba = model.predict_proba(
            dataset["X_eeg"][test_idx],
            dataset["X_gsr"][test_idx],
            dataset["X_bvp"][test_idx],
            dataset["X_fused"][test_idx],
        )
        preds = (proba[:, 1] >= model.threshold_).astype(int)

        all_preds[test_idx] = preds
        all_proba[test_idx] = proba[:, 1]

        fold_acc = accuracy_score(y_all[test_idx], preds)
        fold_bal = balanced_accuracy_score(y_all[test_idx], preds)
        fold_f1 = f1_score(y_all[test_idx], preds, zero_division=0)
        fold_results.append({
            "fold": fold_idx,
            "test_subject": int(test_subject),
            "accuracy": fold_acc,
            "balanced_accuracy": fold_bal,
            "f1": fold_f1,
            "threshold": model.threshold_,
        })

        if verbose:
            print(f"  Fold {fold_idx + 1:02d} | subject {test_subject:02d} | "
                  f"acc={fold_acc:.3f} | bal={fold_bal:.3f} | f1={fold_f1:.3f} | t={model.threshold_:.2f}")

    # Overall metrics across all trials
    overall_acc = accuracy_score(y_all, all_preds)
    overall_bal = balanced_accuracy_score(y_all, all_preds)
    overall_f1 = f1_score(y_all, all_preds, zero_division=0)

    try:
        overall_auc = roc_auc_score(y_all, all_proba)
    except ValueError:
        overall_auc = float("nan")

    report = classification_report(y_all, all_preds, target_names=["low", "high"])

    if verbose:
        print(f"\nOverall LOSO — Acc: {overall_acc:.3f} | BalAcc: {overall_bal:.3f} | "
              f"F1: {overall_f1:.3f} | AUC: {overall_auc:.3f}")
        print(report)

    return {
        "model_name": "sklearn_hierarchical",
        "accuracy": overall_acc,
        "balanced_accuracy": overall_bal,
        "f1": overall_f1,
        "auc": overall_auc,
        "predictions": all_preds,
        "probabilities": all_proba,
        "fold_results": fold_results,
        "classification_report": report,
    }


def save_features(dataset: dict, output_dir: Path = FEATURES_DIR) -> Path:
    """Persist extracted feature matrices to disk for reuse."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "multimodal_features.npz"
    np.savez_compressed(
        out_path,
        X_eeg=dataset["X_eeg"],
        X_gsr=dataset["X_gsr"],
        X_bvp=dataset["X_bvp"],
        X_fused=dataset["X_fused"],
        y=dataset["y"],
        groups=dataset["groups"],
        feature_names=np.array(dataset["feature_names"]),
    )
    return out_path


def run_fusion_pipeline(
    processed_dir: Path = OUTPUT_DIR,
    features_dir: Path = FEATURES_DIR,
    results_dir: Path = FUSION_DIR,
    subject_ids: list[int] | None = None,
    verbose: bool = True,
) -> dict:
    """
    End-to-end: build features → LOSO evaluation → save results.

    Returns the evaluation metrics dict.
    """
    if verbose:
        print("Building multimodal feature dataset...")
    dataset = build_dataset_from_processed(processed_dir, subject_ids)

    feat_path = save_features(dataset, features_dir)
    if verbose:
        print(f"Features saved to: {feat_path}")
        print(f"Dataset: {dataset['X_fused'].shape[0]} trials, "
              f"{dataset['X_fused'].shape[1]} features, "
              f"{len(set(dataset['groups']))} subjects")
        print(f"Class balance: {np.mean(dataset['y']):.2%} high arousal\n")
        print("Running Leave-One-Subject-Out cross-validation...")

    results = evaluate_loso(dataset, verbose=verbose)

    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "loso_results.npz"
    np.savez_compressed(
        results_path,
        accuracy=results["accuracy"],
        balanced_accuracy=results["balanced_accuracy"],
        f1=results["f1"],
        auc=results["auc"],
        predictions=results["predictions"],
        probabilities=results["probabilities"],
        y=dataset["y"],
        groups=dataset["groups"],
    )

    report_path = results_dir / "classification_report.txt"
    report_path.write_text(results["classification_report"], encoding="utf-8")

    if verbose:
        print(f"\nResults saved to: {results_path}")
        print(f"Report saved to: {report_path}")

    return results
