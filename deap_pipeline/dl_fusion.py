"""
Deep learning multimodal fusion using BiLSTM / BiGRU encoders.

Each modality is encoded by a separate bidirectional recurrent network over
1-second temporal windows (60 timesteps per trial). Encoded representations
are concatenated and passed to a classification head.

Input shapes (per batch)
------------------------
  EEG : (batch, 60, 32)  — 32 channels, mean per 1 s window
  GSR : (batch, 60, 1)
  BVP : (batch, 60, 1)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    AROUSAL_LABEL_INDEX,
    AROUSAL_THRESHOLD,
    DL_BATCH_SIZE,
    DL_BVP_INPUT_DIM,
    DL_DROPOUT,
    DL_EEG_HIDDEN,
    DL_EEG_INPUT_DIM,
    DL_EPOCHS,
    DL_GSR_INPUT_DIM,
    DL_LEARNING_RATE,
    DL_N_WINDOWS,
    DL_NUM_LAYERS,
    DL_PATIENCE,
    DL_PERIPH_HIDDEN,
    DL_WINDOW_SIZE,
    FEATURES_DIR,
    FUSION_DIR,
    NUM_SUBJECTS,
    OUTPUT_DIR,
)
from .fusion_model import make_binary_labels


# ---------------------------------------------------------------------------
# Temporal window extraction
# ---------------------------------------------------------------------------

def _to_windows_multichannel(signals: np.ndarray) -> np.ndarray:
    """
    Convert (n_trials, n_channels, n_samples) → (n_trials, n_windows, n_channels).

    Each window aggregates 128 samples (1 s) via mean pooling.
    """
    n_trials, n_channels, n_samples = signals.shape
    expected = DL_N_WINDOWS * DL_WINDOW_SIZE
    if n_samples < expected:
        raise ValueError(f"Expected at least {expected} samples, got {n_samples}")

    trimmed = signals[:, :, :expected]
    reshaped = trimmed.reshape(n_trials, n_channels, DL_N_WINDOWS, DL_WINDOW_SIZE)
    windows = reshaped.mean(axis=-1)  # (trials, channels, windows)
    return np.transpose(windows, (0, 2, 1)).astype(np.float32)


def _to_windows_univariate(signals: np.ndarray) -> np.ndarray:
    """Convert (n_trials, n_samples) → (n_trials, n_windows, 1)."""
    n_trials, n_samples = signals.shape
    expected = DL_N_WINDOWS * DL_WINDOW_SIZE
    trimmed = signals[:, :expected]
    reshaped = trimmed.reshape(n_trials, DL_N_WINDOWS, DL_WINDOW_SIZE)
    windows = reshaped.mean(axis=-1, keepdims=True)
    return windows.astype(np.float32)


def build_sequence_dataset(
    processed_dir: Path = OUTPUT_DIR,
    subject_ids: list[int] | None = None,
) -> dict:
    """
    Load preprocessed signals and convert to 1-second window sequences.

    Only loads normalized signals (not band arrays) to keep memory usage low.
    """
    if subject_ids is None:
        subject_ids = list(range(1, NUM_SUBJECTS + 1))

    eeg_list, gsr_list, bvp_list, label_list, groups = [], [], [], [], []

    for sid in subject_ids:
        npz_path = processed_dir / f"s{sid:02d}_processed.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing preprocessed file: {npz_path}")

        npz = np.load(npz_path)
        eeg_list.append(_to_windows_multichannel(npz["eeg_normalized"]))
        gsr_list.append(_to_windows_univariate(npz["gsr_normalized"]))
        bvp_list.append(_to_windows_univariate(npz["bvp_normalized"]))
        label_list.append(npz["labels"])
        groups.extend([sid] * npz["labels"].shape[0])

    labels = np.vstack(label_list)
    return {
        "X_eeg_seq": np.vstack(eeg_list),
        "X_gsr_seq": np.vstack(gsr_list),
        "X_bvp_seq": np.vstack(bvp_list),
        "y": make_binary_labels(labels),
        "groups": np.array(groups),
    }


# ---------------------------------------------------------------------------
# PyTorch model
# ---------------------------------------------------------------------------

class ModalityEncoder(nn.Module):
    """Bidirectional LSTM or GRU encoder for one modality's temporal sequence."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        rnn_type: str = "bigru",
        num_layers: int = DL_NUM_LAYERS,
        dropout: float = DL_DROPOUT,
    ):
        super().__init__()
        rnn_type = rnn_type.lower()
        rnn_cls = nn.GRU if "gru" in rnn_type else nn.LSTM
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_dim = hidden_dim * 2  # bidirectional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        _, hidden = self.rnn(x)

        if isinstance(hidden, tuple):  # LSTM returns (h, c)
            hidden = hidden[0]

        # hidden: (num_layers * 2, batch, hidden_dim) → take last layer
        forward_h = hidden[-2]
        backward_h = hidden[-1]
        return torch.cat([forward_h, backward_h], dim=1)


class MultiModalRNNFusion(nn.Module):
    """
    Multimodal fusion network with separate BiLSTM/BiGRU encoders.

    Architecture
    ------------
    EEG encoder (BiRNN) ──┐
    GSR encoder (BiRNN) ──┼── concat → MLP → 2-class logits
    BVP encoder (BiRNN) ──┘
    """

    def __init__(self, rnn_type: str = "bigru", dropout: float = DL_DROPOUT):
        super().__init__()
        self.eeg_encoder = ModalityEncoder(
            DL_EEG_INPUT_DIM, DL_EEG_HIDDEN, rnn_type=rnn_type, dropout=dropout
        )
        self.gsr_encoder = ModalityEncoder(
            DL_GSR_INPUT_DIM, DL_PERIPH_HIDDEN, rnn_type=rnn_type, dropout=dropout
        )
        self.bvp_encoder = ModalityEncoder(
            DL_BVP_INPUT_DIM, DL_PERIPH_HIDDEN, rnn_type=rnn_type, dropout=dropout
        )

        fusion_dim = (
            self.eeg_encoder.output_dim
            + self.gsr_encoder.output_dim
            + self.bvp_encoder.output_dim
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(
        self,
        x_eeg: torch.Tensor,
        x_gsr: torch.Tensor,
        x_bvp: torch.Tensor,
    ) -> torch.Tensor:
        eeg_repr = self.eeg_encoder(x_eeg)
        gsr_repr = self.gsr_encoder(x_gsr)
        bvp_repr = self.bvp_encoder(x_bvp)
        fused = torch.cat([eeg_repr, gsr_repr, bvp_repr], dim=1)
        return self.classifier(fused)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def _make_loader(
    X_eeg: np.ndarray,
    X_gsr: np.ndarray,
    X_bvp: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X_eeg),
        torch.from_numpy(X_gsr),
        torch.from_numpy(X_bvp),
        torch.from_numpy(y.astype(np.int64)),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _compute_class_weights(y: np.ndarray) -> torch.Tensor:
    """Inverse-frequency class weights for imbalanced arousal labels."""
    counts = np.bincount(y, minlength=2).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(y) / (2.0 * counts)
    return torch.from_numpy(weights)


def _train_one_fold(
    model: MultiModalRNNFusion,
    X_eeg: np.ndarray,
    X_gsr: np.ndarray,
    X_bvp: np.ndarray,
    y: np.ndarray,
    device: torch.device,
) -> MultiModalRNNFusion:
    """Train the fusion network on one LOSO training split."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=DL_LEARNING_RATE)
    class_weights = _compute_class_weights(y).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    loader = _make_loader(X_eeg, X_gsr, X_bvp, y, DL_BATCH_SIZE, shuffle=True)
    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    model.train()
    for _epoch in range(DL_EPOCHS):
        epoch_loss = 0.0
        for batch_eeg, batch_gsr, batch_bvp, batch_y in loader:
            batch_eeg = batch_eeg.to(device)
            batch_gsr = batch_gsr.to(device)
            batch_bvp = batch_bvp.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_eeg, batch_gsr, batch_bvp)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= max(len(loader), 1)
        if epoch_loss < best_loss - 1e-4:
            best_loss = epoch_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= DL_PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _predict_proba(
    model: MultiModalRNNFusion,
    X_eeg: np.ndarray,
    X_gsr: np.ndarray,
    X_bvp: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Return P(high arousal) for each sample."""
    model.eval()
    loader = _make_loader(X_eeg, X_gsr, X_bvp, np.zeros(len(X_eeg)), batch_size, shuffle=False)
    probas = []
    for batch_eeg, batch_gsr, batch_bvp, _ in loader:
        logits = model(
            batch_eeg.to(device),
            batch_gsr.to(device),
            batch_bvp.to(device),
        )
        proba = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        probas.append(proba)
    return np.concatenate(probas)


def _tune_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Pick decision threshold that maximizes F1 on training predictions."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.25, 0.75, 0.05):
        preds = (proba >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


# ---------------------------------------------------------------------------
# LOSO evaluation
# ---------------------------------------------------------------------------

def evaluate_dl_loso(
    dataset: dict,
    rnn_type: str = "bigru",
    verbose: bool = True,
) -> dict:
    """
    Leave-One-Subject-Out evaluation for BiLSTM/BiGRU fusion.

    Parameters
    ----------
    rnn_type : 'bigru' or 'bilstm'
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logo = LeaveOneGroupOut()
    groups = dataset["groups"]
    y_all = dataset["y"]

    all_preds = np.zeros_like(y_all)
    all_proba = np.zeros(len(y_all), dtype=np.float64)
    fold_results = []

    if verbose:
        print(f"Device: {device} | RNN type: {rnn_type.upper()}")

    for fold_idx, (train_idx, test_idx) in enumerate(
        logo.split(dataset["X_eeg_seq"], y_all, groups)
    ):
        test_subject = int(groups[test_idx[0]])
        y_train = y_all[train_idx]

        # Skip fold if training set has only one class
        if len(np.unique(y_train)) < 2:
            if verbose:
                print(f"  Fold {fold_idx + 1:02d} | subject {test_subject:02d} | skipped (single class in train)")
            continue

        model = MultiModalRNNFusion(rnn_type=rnn_type)
        model = _train_one_fold(
            model,
            dataset["X_eeg_seq"][train_idx],
            dataset["X_gsr_seq"][train_idx],
            dataset["X_bvp_seq"][train_idx],
            y_train,
            device,
        )

        train_proba = _predict_proba(
            model,
            dataset["X_eeg_seq"][train_idx],
            dataset["X_gsr_seq"][train_idx],
            dataset["X_bvp_seq"][train_idx],
            device,
        )
        threshold = _tune_threshold(y_train, train_proba)

        test_proba = _predict_proba(
            model,
            dataset["X_eeg_seq"][test_idx],
            dataset["X_gsr_seq"][test_idx],
            dataset["X_bvp_seq"][test_idx],
            device,
        )
        test_preds = (test_proba >= threshold).astype(int)

        all_preds[test_idx] = test_preds
        all_proba[test_idx] = test_proba

        fold_acc = accuracy_score(y_all[test_idx], test_preds)
        fold_f1 = f1_score(y_all[test_idx], test_preds, zero_division=0)
        fold_bal = balanced_accuracy_score(y_all[test_idx], test_preds)
        fold_results.append({
            "fold": fold_idx,
            "test_subject": test_subject,
            "accuracy": fold_acc,
            "balanced_accuracy": fold_bal,
            "f1": fold_f1,
            "threshold": threshold,
        })

        if verbose:
            print(
                f"  Fold {fold_idx + 1:02d} | subject {test_subject:02d} | "
                f"acc={fold_acc:.3f} | bal={fold_bal:.3f} | f1={fold_f1:.3f} | t={threshold:.2f}"
            )

    overall_acc = accuracy_score(y_all, all_preds)
    overall_bal = balanced_accuracy_score(y_all, all_preds)
    overall_f1 = f1_score(y_all, all_preds, zero_division=0)
    overall_auc = roc_auc_score(y_all, all_proba)
    report = classification_report(y_all, all_preds, target_names=["low", "high"])

    if verbose:
        print(
            f"\nOverall LOSO — Acc: {overall_acc:.3f} | BalAcc: {overall_bal:.3f} | "
            f"F1: {overall_f1:.3f} | AUC: {overall_auc:.3f}"
        )
        print(report)

    return {
        "model_name": rnn_type,
        "accuracy": overall_acc,
        "balanced_accuracy": overall_bal,
        "f1": overall_f1,
        "auc": overall_auc,
        "predictions": all_preds,
        "probabilities": all_proba,
        "fold_results": fold_results,
        "classification_report": report,
    }


def run_dl_fusion_pipeline(
    rnn_type: str = "bigru",
    processed_dir: Path = OUTPUT_DIR,
    results_dir: Path = FUSION_DIR,
    subject_ids: list[int] | None = None,
    verbose: bool = True,
) -> dict:
    """Build sequence dataset and run DL fusion with LOSO evaluation."""
    if verbose:
        print(f"Building temporal sequence dataset ({DL_N_WINDOWS} windows × {DL_WINDOW_SIZE} samples)...")
    dataset = build_sequence_dataset(processed_dir, subject_ids)

    if verbose:
        print(f"Dataset: {dataset['X_eeg_seq'].shape[0]} trials | "
              f"EEG seq {dataset['X_eeg_seq'].shape} | "
              f"class balance {dataset['y'].mean():.1%} high arousal\n")
        print(f"Running LOSO — {rnn_type.upper()} multimodal fusion...")

    results = evaluate_dl_loso(dataset, rnn_type=rnn_type, verbose=verbose)

    results_dir.mkdir(parents=True, exist_ok=True)
    tag = rnn_type.lower()
    np.savez_compressed(
        results_dir / f"loso_{tag}_results.npz",
        accuracy=results["accuracy"],
        balanced_accuracy=results["balanced_accuracy"],
        f1=results["f1"],
        auc=results["auc"],
        predictions=results["predictions"],
        probabilities=results["probabilities"],
        y=dataset["y"],
        groups=dataset["groups"],
    )
    (results_dir / f"classification_report_{tag}.txt").write_text(
        results["classification_report"], encoding="utf-8"
    )

    if verbose:
        print(f"\nResults saved to: {results_dir / f'loso_{tag}_results.npz'}")

    return results
