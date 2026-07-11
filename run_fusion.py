"""
Run multimodal fusion models with Leave-One-Subject-Out evaluation.

Models
------
  sklearn  — fixed hierarchical late fusion (Logistic Regression + threshold tuning)
  bigru    — BiGRU encoders per modality + MLP classifier
  bilstm   — BiLSTM encoders per modality + MLP classifier
  all      — run and compare every model

Usage:
    python run_fusion.py --model bigru
    python run_fusion.py --model all
"""

from deap_pipeline.dl_fusion import run_dl_fusion_pipeline
from deap_pipeline.fusion_model import run_fusion_pipeline


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run multimodal fusion models")
    parser.add_argument(
        "--model",
        choices=["sklearn", "bigru", "bilstm", "all"],
        default="all",
        help="Fusion model to train/evaluate (default: all)",
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    args = parser.parse_args()

    models = ["sklearn", "bigru", "bilstm"] if args.model == "all" else [args.model]
    summaries = []

    for model_name in models:
        print("\n" + "=" * 72)
        print(f"MODEL: {model_name.upper()}")
        print("=" * 72)

        if model_name == "sklearn":
            result = run_fusion_pipeline(subject_ids=args.subjects)
        else:
            result = run_dl_fusion_pipeline(rnn_type=model_name, subject_ids=args.subjects)

        summaries.append({
            "model": model_name,
            "accuracy": result["accuracy"],
            "balanced_accuracy": result["balanced_accuracy"],
            "f1": result["f1"],
            "auc": result["auc"],
        })

    if len(summaries) > 1:
        print("\n" + "=" * 72)
        print("COMPARISON SUMMARY")
        print("=" * 72)
        print(f"{'Model':<20} {'Acc':>6} {'BalAcc':>7} {'F1':>6} {'AUC':>6}")
        print("-" * 72)
        for s in summaries:
            print(f"{s['model']:<20} {s['accuracy']:6.3f} {s['balanced_accuracy']:7.3f} "
                  f"{s['f1']:6.3f} {s['auc']:6.3f}")
        best = max(summaries, key=lambda x: x["balanced_accuracy"])
        print(f"\nBest by balanced accuracy: {best['model']} (BalAcc={best['balanced_accuracy']:.3f})")


if __name__ == "__main__":
    main()
