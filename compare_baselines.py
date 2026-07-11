"""Quick baseline comparison using saved feature matrix."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from pathlib import Path

base = Path(__file__).resolve().parent
f = np.load(base / "features" / "multimodal_features.npz")
y, groups = f["y"], f["groups"]
logo = LeaveOneGroupOut()

def run_loso(X, name):
    preds = np.zeros_like(y)
    proba = np.zeros(len(y))
    for tr, te in logo.split(X, y, groups):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X[tr], y[tr])
        preds[te] = pipe.predict(X[te])
        proba[te] = pipe.predict_proba(X[te])[:, 1]
    print(f"{name:<32} acc={accuracy_score(y,preds):.3f}  bal={balanced_accuracy_score(y,preds):.3f}  "
          f"f1={f1_score(y,preds,zero_division=0):.3f}  auc={roc_auc_score(y,proba):.3f}  pred_hi={preds.mean():.1%}")

print("Model comparison (LOSO, balanced logistic regression)")
print("-" * 90)
run_loso(f["X_eeg"], "EEG only (13 feat)")
run_loso(f["X_gsr"], "GSR only (7 feat)")
run_loso(f["X_bvp"], "BVP only (6 feat)")
run_loso(f["X_fused"], "All features flat (26 feat)")

res = np.load(base / "fusion_results" / "loso_results.npz")
preds, proba = res["predictions"], res["probabilities"]
print(f"{'Hierarchical fusion (current)':<32} acc={accuracy_score(y,preds):.3f}  "
      f"bal={balanced_accuracy_score(y,preds):.3f}  f1={f1_score(y,preds,zero_division=0):.3f}  "
      f"auc={roc_auc_score(y,proba):.3f}  pred_hi={preds.mean():.1%}")

naive = np.zeros_like(y)
print(f"{'Naive: always LOW':<32} acc={accuracy_score(y,naive):.3f}  "
      f"bal={balanced_accuracy_score(y,naive):.3f}  f1=0.000  pred_hi=0.0%")
