"""Analyze LOSO fusion results and compare with single-modality baselines."""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from deap_pipeline.fusion_model import HierarchicalLateFusionModel, build_dataset_from_processed


def evaluate_single_modality(X, y, groups, name):
    """LOSO with a simple pipeline for one modality baseline."""
    logo = LeaveOneGroupOut()
    preds = np.zeros_like(y)
    proba = np.zeros(len(y))

    for train_idx, test_idx in logo.split(X, y, groups):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X[train_idx], y[train_idx])
        preds[test_idx] = pipe.predict(X[test_idx])
        proba[test_idx] = pipe.predict_proba(X[test_idx])[:, 1]

    return {
        "name": name,
        "accuracy": accuracy_score(y, preds),
        "balanced_accuracy": balanced_accuracy_score(y, preds),
        "f1_high": f1_score(y, preds, zero_division=0),
        "auc": roc_auc_score(y, proba),
        "pred_high_rate": preds.mean(),
        "cm": confusion_matrix(y, preds),
    }


def main():
    base = PROJECT_ROOT
    res_path = base / "fusion_results" / "loso_results.npz"

    if not res_path.exists():
        print("No fusion results found. Run run_fusion.py first.")
        return

    res = np.load(res_path, allow_pickle=True)
    y = res["y"]
    preds = res["predictions"]
    proba = res["probabilities"]
    groups = res["groups"]

    print("=" * 72)
    print("FUSION MODEL — OVERALL LOSO RESULTS")
    print("=" * 72)
    print(f"Total trials      : {len(y)}")
    print(f"Subjects          : {len(np.unique(groups))}")
    print(f"Actual class split: low={int((y == 0).sum())} ({y.mean():.1%} high arousal)")
    print(f"Accuracy          : {float(res['accuracy']):.3f}")
    print(f"Balanced accuracy : {balanced_accuracy_score(y, preds):.3f}")
    print(f"F1 (high class)   : {float(res['f1']):.3f}")
    print(f"AUC-ROC           : {float(res['auc']):.3f}")
    cm = confusion_matrix(y, preds)
    print(f"Confusion matrix  : TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")
    print(f"Predicted high    : {int(preds.sum())} trials ({preds.mean():.1%})")
    print(f"Mean P(high)|low  : {proba[y == 0].mean():.3f}")
    print(f"Mean P(high)|high : {proba[y == 1].mean():.3f}")

    print("\n" + "=" * 72)
    print("PER-SUBJECT LOSO TABLE")
    print("=" * 72)
    header = f"{'Subj':>4} {'Acc':>6} {'BalAcc':>7} {'F1_hi':>6} {'AUC':>6} {'ActHi':>6} {'PredHi':>7}"
    print(header)
    print("-" * 72)

    bal_accs, f1s, aucs = [], [], []
    for sid in sorted(np.unique(groups)):
        mask = groups == sid
        yt, yp, ypr = y[mask], preds[mask], proba[mask]
        acc = accuracy_score(yt, yp)
        bal = balanced_accuracy_score(yt, yp)
        f1h = f1_score(yt, yp, zero_division=0)
        auc = roc_auc_score(yt, ypr) if len(np.unique(yt)) > 1 else float("nan")
        bal_accs.append(bal)
        f1s.append(f1h)
        aucs.append(auc)
        print(f"{sid:4d} {acc:6.3f} {bal:7.3f} {f1h:6.3f} {auc:6.3f} {int(yt.sum()):6d} {int(yp.sum()):7d}")

    print("-" * 72)
    print(f"{'MEAN':>4} {accuracy_score(y,preds):6.3f} {np.mean(bal_accs):7.3f} "
          f"{np.mean(f1s):6.3f} {np.nanmean(aucs):6.3f}")

    print("\n" + "=" * 72)
    print("SINGLE-MODALITY BASELINES (same LOSO protocol)")
    print("=" * 72)
    dataset = build_dataset_from_processed()

    baselines = [
        evaluate_single_modality(dataset["X_eeg"], y, groups, "EEG only"),
        evaluate_single_modality(dataset["X_gsr"], y, groups, "GSR only"),
        evaluate_single_modality(dataset["X_bvp"], y, groups, "BVP only"),
        evaluate_single_modality(dataset["X_fused"], y, groups, "All features (no hierarchy)"),
    ]

    fusion_row = {
        "name": "Hierarchical fusion (current)",
        "accuracy": float(res["accuracy"]),
        "balanced_accuracy": balanced_accuracy_score(y, preds),
        "f1_high": float(res["f1"]),
        "auc": float(res["auc"]),
        "pred_high_rate": preds.mean(),
        "cm": cm,
    }
    baselines.append(fusion_row)

    naive_preds = np.zeros_like(y)
    naive_row = {
        "name": "Naive: always predict LOW",
        "accuracy": accuracy_score(y, naive_preds),
        "balanced_accuracy": balanced_accuracy_score(y, naive_preds),
        "f1_high": f1_score(y, naive_preds, zero_division=0),
        "auc": 0.5,
        "pred_high_rate": 0.0,
        "cm": confusion_matrix(y, naive_preds),
    }
    baselines.insert(0, naive_row)

    print(f"{'Model':<30} {'Acc':>6} {'BalAcc':>7} {'F1_hi':>6} {'AUC':>6} {'PredHi%':>8}")
    print("-" * 72)
    for b in baselines:
        print(f"{b['name']:<30} {b['accuracy']:6.3f} {b['balanced_accuracy']:7.3f} "
              f"{b['f1_high']:6.3f} {b['auc']:6.3f} {b['pred_high_rate']:8.1%}")

    print("\n" + "=" * 72)
    print("INTERPRETATION")
    print("=" * 72)
    if float(res["f1"]) < 0.15:
        print("WARNING: F1 for high-arousal class is very low.")
        print("  -> Model is mostly predicting 'low arousal' (class imbalance effect).")
        print("  -> Accuracy (75%) is misleading — a naive 'always low' classifier gets ~77%.")
    if float(res["auc"]) > 0.55:
        print("POSITIVE: AUC > 0.55 means the model has some discriminative signal.")
    else:
        print("CONCERN: AUC near 0.5 suggests weak separation between classes.")


if __name__ == "__main__":
    main()
