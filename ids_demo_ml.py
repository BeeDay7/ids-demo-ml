\"\"\"
Intrusion Detection Simulator (ML Demo)
- Synthetic CPS traffic generator
- Train/test split
- Logistic Regression baseline
- Metrics: Confusion matrix, precision/recall/F1, ROC-AUC
- Reproducible, no external data

Author: [Your Name]
License: MIT (or your preference)
\"\"\"

from __future__ import annotations
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt
import sys


def generate_synthetic_cps(
    n: int = 5000,
    attack_ratio: float = 0.18,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    \"\"\"
    Create synthetic CPS 'packets' with mixed numeric features.

    Features (example):
      - signal_amp:     amplitude of control/telemetry signal
      - jitter_ms:      timing jitter (ms)
      - pkt_size:       packet size (bytes)
      - src_entropy:    Shannon entropy proxy (header variability)
      - dst_role:       encoded role of destination (0=HMI, 1=PLC, 2=Historian)

    Label:
      - y=1 attack, y=0 normal
    \"\"\"
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < attack_ratio).astype(int)

    # Base distributions
    signal_normal = rng.normal(40, 8, n)      # normal signals
    signal_attack = rng.normal(95, 10, n)     # amplified/abnormal

    jitter_normal = rng.gamma(2.0, 3.0, n)    # small jitter
    jitter_attack = rng.gamma(4.0, 5.0, n)    # larger jitter

    size_normal = rng.normal(450, 60, n)      # bytes
    size_attack = rng.normal(700, 90, n)      # bigger payloads

    entropy_normal = rng.normal(2.2, 0.3, n)
    entropy_attack = rng.normal(3.1, 0.4, n)

    dst_role = rng.integers(0, 3, n)          # categorical 0..2

    # Mix by label
    signal = np.where(y == 1, signal_attack, signal_normal)
    jitter = np.where(y == 1, jitter_attack, jitter_normal)
    size = np.where(y == 1, size_attack, size_normal)
    entropy = np.where(y == 1, entropy_attack, entropy_normal)

    # Mild correlations & noise
    corr = 0.15 * (signal - signal.mean()) + 0.1 * (size - size.mean())
    jitter = jitter + corr / 10
    entropy = entropy + np.random.default_rng(seed+1).normal(0, 0.05, n)

    X = np.column_stack([signal, jitter, size, entropy, dst_role])
    return X.astype(float), y


def train_baseline(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 7,
    plot: bool = True,
) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    # Scale numeric columns (exclude last column: dst_role categorical)
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train[:, :4])
    X_test_num = scaler.transform(X_test[:, :4])

    X_train_proc = np.column_stack([X_train_num, X_train[:, 4]])
    X_test_proc = np.column_stack([X_test_num, X_test[:, 4]])

    clf = LogisticRegression(max_iter=200, n_jobs=None)
    clf.fit(X_train_proc, y_train)

    y_pred = clf.predict(X_test_proc)
    y_prob = clf.predict_proba(X_test_proc)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=3)
    auc = roc_auc_score(y_test, y_prob)

    print("=== Confusion Matrix ===")
    print(cm)
    print("\n=== Classification Report ===")
    print(report)
    print(f"ROC-AUC: {auc:.3f}")

    results = {"cm": cm, "report": report, "auc": auc}

    if plot:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.figure()
        plt.plot(fpr, tpr, label=f"LogReg (AUC={auc:.3f})")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve – IDS Baseline")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig("roc_curve.png", dpi=160)
        print("\nSaved ROC curve to roc_curve.png")

    return results


def main():
    # Basic CLI hooks to tweak size/ratio quickly
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.18

    X, y = generate_synthetic_cps(n=n, attack_ratio=ratio, seed=42)
    _ = train_baseline(X, y, seed=7, plot=True)


if __name__ == "__main__":
    main()
