"""Intrusion detection on synthetic cyber-physical (CPS) network traffic.

Compares three detectors on two scenarios and reports metrics that stay
honest under class imbalance:

Detectors
  * threshold    rule-based anomaly score: largest z-score against normal
                 training traffic (needs no attack labels)
  * logreg       logistic regression (supervised)
  * forest       random forest (supervised)

Scenarios
  * easy         loud attacks, 18% attack rate; features barely overlap
  * realistic    stealthy attacks that mimic normal traffic, 3% attack rate

Metrics
  * ROC-AUC
  * PR-AUC (average precision); its chance level is the attack rate
  * recall at a 1% false-positive rate, i.e. what an analyst would see if
    the alert budget allows 1 false alarm per 100 normal packets

The point: on the easy scenario every detector looks near perfect, which says
more about the data than the detector. The realistic scenario separates them.

Usage:
    python ids_demo_ml.py              # both scenarios, writes roc_pr_curves.png
    python ids_demo_ml.py --no-plot

Author: Abidemi Kuburat Adedeji. License: MIT.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["signal_amp", "jitter_ms", "pkt_size", "src_entropy", "dst_role"]
NUMERIC = slice(0, 4)
ROLE = 4  # 0 = HMI, 1 = PLC, 2 = historian


@dataclass(frozen=True)
class Scenario:
    name: str
    attack_ratio: float
    stealth: float  # 0 = loud attacks, 1 = attacks identical to normal traffic


SCENARIOS = (
    Scenario("easy", attack_ratio=0.18, stealth=0.0),
    Scenario("realistic", attack_ratio=0.03, stealth=0.8),
)


def generate_traffic(n: int, scenario: Scenario, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic CPS packets. Attack features are pulled toward normal by `stealth`."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < scenario.attack_ratio).astype(int)
    s = scenario.stealth

    def mix(normal_mean: float, attack_mean: float) -> float:
        return attack_mean + s * (normal_mean - attack_mean)

    signal = np.where(y == 1, rng.normal(mix(40, 95), 10, n), rng.normal(40, 8, n))
    jitter = np.where(y == 1, rng.gamma(2.0 + 2.0 * (1 - s), 3.0 + 2.0 * (1 - s), n), rng.gamma(2.0, 3.0, n))
    size = np.where(y == 1, rng.normal(mix(450, 700), 80, n), rng.normal(450, 60, n))
    entropy = np.where(y == 1, rng.normal(mix(2.2, 3.1), 0.35, n), rng.normal(2.2, 0.3, n))
    # Attacks favour PLCs (they target control), normal traffic is spread evenly.
    role = np.where(y == 1, rng.choice(3, n, p=[0.2, 0.6, 0.2]), rng.integers(0, 3, n))
    X = np.column_stack([signal, jitter, size, entropy, role]).astype(float)
    return X, y


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[fpr <= max_fpr].max())


class ThresholdDetector:
    """Unsupervised rule: score = largest absolute z-score against normal traffic."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> ThresholdDetector:
        normal = X[y == 0, NUMERIC]
        self.mean_ = normal.mean(axis=0)
        self.std_ = normal.std(axis=0)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.abs((X[:, NUMERIC] - self.mean_) / self.std_).max(axis=1)


def prepare(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale numeric features and one-hot encode the destination role."""
    scaler = StandardScaler().fit(X_train[:, NUMERIC])
    onehot = OneHotEncoder(categories=[[0.0, 1.0, 2.0]], sparse_output=False).fit(X_train[:, [ROLE]])

    def transform(X: np.ndarray) -> np.ndarray:
        return np.hstack([scaler.transform(X[:, NUMERIC]), onehot.transform(X[:, [ROLE]])])

    return transform(X_train), transform(X_test)


def evaluate(scenario: Scenario, n: int, seed: int) -> dict[str, dict[str, object]]:
    X, y = generate_traffic(n, scenario, seed)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    Z_train, Z_test = prepare(X_train, X_test)

    scores = {
        "threshold": ThresholdDetector().fit(X_train, y_train).score(X_test),
        "logreg": LogisticRegression(max_iter=1000).fit(Z_train, y_train).predict_proba(Z_test)[:, 1],
        "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1)
        .fit(Z_train, y_train)
        .predict_proba(Z_test)[:, 1],
    }
    return {
        name: {
            "roc_auc": roc_auc_score(y_test, s),
            "pr_auc": average_precision_score(y_test, s),
            "recall_at_1pct_fpr": recall_at_fpr(y_test, s),
            "y_test": y_test,
            "scores": s,
        }
        for name, s in scores.items()
    }


def plot(results: dict[str, dict[str, dict[str, object]]], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for row, (scenario, by_model) in enumerate(results.items()):
        roc_ax, pr_ax = axes[row]
        for model, r in by_model.items():
            y_true, s = r["y_test"], r["scores"]
            fpr, tpr, _ = roc_curve(y_true, s)
            prec, rec, _ = precision_recall_curve(y_true, s)
            roc_ax.plot(fpr, tpr, label=f"{model} (AUC {r['roc_auc']:.3f})")
            pr_ax.plot(rec, prec, label=f"{model} (AP {r['pr_auc']:.3f})")
        base_rate = float(np.mean(next(iter(by_model.values()))["y_test"]))
        roc_ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        pr_ax.axhline(base_rate, color="k", linestyle="--", linewidth=0.8, label=f"chance ({base_rate:.2f})")
        roc_ax.set(title=f"ROC: {scenario}", xlabel="False positive rate", ylabel="True positive rate")
        pr_ax.set(title=f"Precision-recall: {scenario}", xlabel="Recall", ylabel="Precision")
        roc_ax.legend(loc="lower right", fontsize=8)
        pr_ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\nSaved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20_000, help="packets per scenario (default 20000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    results = {sc.name: evaluate(sc, args.n, args.seed) for sc in SCENARIOS}

    print(f"{'scenario':<10} {'detector':<10} {'ROC-AUC':>8} {'PR-AUC':>8} {'recall@1%FPR':>13}")
    for scenario, by_model in results.items():
        for model, r in by_model.items():
            print(
                f"{scenario:<10} {model:<10} {r['roc_auc']:>8.3f} {r['pr_auc']:>8.3f} "
                f"{r['recall_at_1pct_fpr']:>13.3f}"
            )

    if not args.no_plot:
        plot(results, "roc_pr_curves.png")


if __name__ == "__main__":
    main()
