import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.load_data import find_second_csv, load_custom_phishing_csv, load_uci_phishing


def profile_and_score(
    bundle_path: Path,
    X: pd.DataFrame,
    y: pd.Series,
    display_name: str,
    citation: str,
    feature_style: str,
) -> dict:
    bundle = joblib.load(bundle_path)
    ebm = bundle["model"]
    seed = bundle.get("random_state", 42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )

    t0 = time.perf_counter()
    y_pred = ebm.predict(X_test)
    y_prob = ebm.predict_proba(X_test)[:, 1]
    latency_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = (fp / (fp + tn) * 100) if (fp + tn) > 0 else 0.0
    fnr = (fn / (fn + tp) * 100) if (fn + tp) > 0 else 0.0

    importances = ebm.term_importances()
    ranked_idx = np.argsort(importances)[::-1][:10]
    top_terms = [
        {
            "rank": rank + 1,
            "term": ebm.term_names_[i],
            "is_interaction": " & " in ebm.term_names_[i],
            "score": round(float(importances[i]), 5),
        }
        for rank, i in enumerate(ranked_idx)
    ]

    n_phish = int((y == 1).sum())
    n_legit = int((y == 0).sum())

    return {
        "display_name": display_name,
        "citation": citation,
        "feature_style": feature_style,
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X.shape[1]),
        "phishing_count": n_phish,
        "legitimate_count": n_legit,
        "phishing_pct": round(n_phish / len(y) * 100, 2),
        "train_seconds": round(float(bundle.get("train_seconds", 0.0)), 2),
        "latency_ms": round(float(latency_ms), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred) * 100), 2),
        "precision": round(float(precision_score(y_test, y_pred) * 100), 2),
        "recall": round(float(recall_score(y_test, y_pred) * 100), 2),
        "f1": round(float(f1_score(y_test, y_pred) * 100), 2),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob) * 100), 2),
        "fpr": round(float(fpr), 2),
        "fnr": round(float(fnr), 2),
        "cm": cm,
        "top_terms": top_terms,
        "top10_interaction_count": sum(1 for t in top_terms if t["is_interaction"]),
    }


def plot_metrics_bar(d1: dict, d2: dict, out_path: Path) -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    vals_1 = [d1[k] for k in keys]
    vals_2 = [d2[k] for k in keys]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars1 = ax.bar(x - width / 2, vals_1, width, label=d1["display_name"], color="#2b5c8f")
    bars2 = ax.bar(x + width / 2, vals_2, width, label=d2["display_name"], color="#1b9e77")

    low = max(0, min(vals_1 + vals_2) - 4)
    ax.set_ylim(low, 100.8)
    ax.set_ylabel("Score (%)")
    ax.set_title("EBM Classification Performance: UCI (30 Features) vs. PhiUSIIL (51 Features)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_confusion_matrices(d1: dict, d2: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    class_names = ["Legitimate (0)", "Phishing (1)"]

    for ax, data in zip(axes, (d1, d2)):
        cm = data["cm"]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_title(f"{data['display_name']}\n(Test n = {data['n_test']:,})")

        for i in range(2):
            for j in range(2):
                text_color = "white" if cm_norm[i, j] > 55 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({cm_norm[i, j]:.2f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=9.5,
                    fontweight="bold",
                )

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Row Recall (%)")
    plt.suptitle("Holdout Confusion Matrices Across Datasets (1 = Phishing)", fontsize=12, y=1.02)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_top_drivers(d1: dict, d2: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, data in zip(axes, (d1, d2)):
        items = data["top_terms"][::-1]
        labels = [t["term"] for t in items]
        scores = [t["score"] for t in items]
        colors = ["#d95f02" if t["is_interaction"] else "#1b9e77" for t in items]

        ax.barh(labels, scores, color=colors)
        ax.set_xlabel("Mean Absolute Log-Odds Contribution")
        ax.set_title(f"Top 10 EBM Terms — {data['display_name']}")
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Cross-Dataset EBM Explainability Shift (Green = Single Feature | Orange = Pairwise Interaction)",
        fontsize=11.5,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(d1: dict, d2: dict, out_path: Path) -> str:
    def delta(val2: float, val1: float, suffix: str = "%") -> str:
        diff = val2 - val1
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.2f}{suffix}"

    lines = [
        "# Cross-Dataset EBM Comparison: UCI Phishing Websites vs. PhiUSIIL",
        "",
        "## 1. Dataset Structural Comparison",
        "",
        f"| Dimension | {d1['display_name']} | {d2['display_name']} |",
        "| :--- | :--- | :--- |",
        f"| **Reference** | {d1['citation']} | {d2['citation']} |",
        f"| **Total Instances** | {d1['n_samples']:,} | {d2['n_samples']:,} |",
        f"| **Train / Holdout Split (80/20)** | {d1['n_train']:,} / {d1['n_test']:,} | {d2['n_train']:,} / {d2['n_test']:,} |",
        f"| **Model Input Features** | {d1['n_features']} | {d2['n_features']} |",
        f"| **Feature Representation** | {d1['feature_style']} | {d2['feature_style']} |",
        f"| **Class Balance (Phishing / Legit)** | {d1['phishing_count']:,} ({d1['phishing_pct']}%) / {d1['legitimate_count']:,} | {d2['phishing_count']:,} ({d2['phishing_pct']}%) / {d2['legitimate_count']:,} |",
        "",
        "## 2. Holdout Classification & Efficiency Comparison",
        "",
        f"| Metric | {d1['display_name']} | {d2['display_name']} | Delta (PhiUSIIL - UCI) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Accuracy** | {d1['accuracy']:.2f}% | {d2['accuracy']:.2f}% | {delta(d2['accuracy'], d1['accuracy'])} |",
        f"| **Precision (Phishing)** | {d1['precision']:.2f}% | {d2['precision']:.2f}% | {delta(d2['precision'], d1['precision'])} |",
        f"| **Recall (Phishing)** | {d1['recall']:.2f}% | {d2['recall']:.2f}% | {delta(d2['recall'], d1['recall'])} |",
        f"| **F1-Score** | {d1['f1']:.2f}% | {d2['f1']:.2f}% | {delta(d2['f1'], d1['f1'])} |",
        f"| **ROC-AUC** | {d1['roc_auc']:.2f}% | {d2['roc_auc']:.2f}% | {delta(d2['roc_auc'], d1['roc_auc'])} |",
        f"| **False Positive Rate (FPR)** | {d1['fpr']:.2f}% | {d2['fpr']:.2f}% | {delta(d2['fpr'], d1['fpr'])} |",
        f"| **False Negative Rate (FNR)** | {d1['fnr']:.2f}% | {d2['fnr']:.2f}% | {delta(d2['fnr'], d1['fnr'])} |",
        f"| **Training Time** | {d1['train_seconds']:.2f}s | {d2['train_seconds']:.2f}s | {delta(d2['train_seconds'], d1['train_seconds'], 's')} |",
        f"| **Inference Latency / URL** | {d1['latency_ms']:.4f} ms | {d2['latency_ms']:.4f} ms | {delta(d2['latency_ms'], d1['latency_ms'], ' ms')} |",
        "",
        "## 3. Top 10 Global EBM Risk Drivers (Feature & Interaction Comparison)",
        "",
        f"| Rank | {d1['display_name']} Term | Score | {d2['display_name']} Term | Score |",
        "| :---: | :--- | :---: | :--- | :---: |",
    ]

    for i in range(10):
        t1 = d1["top_terms"][i]
        t2 = d2["top_terms"][i]
        lines.append(
            f"| {i + 1} | `{t1['term']}` | {t1['score']:.4f} | `{t2['term']}` | {t2['score']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"- **Pairwise Interactions in Top 10:** {d1['top10_interaction_count']}/10 for {d1['display_name']} vs. {d2['top10_interaction_count']}/10 for {d2['display_name']}.",
        ]
    )

    report_text = "\n".join(lines) + "\n"
    out_path.write_text(report_text, encoding="utf-8")
    return report_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trained EBM models across UCI and PhiUSIIL datasets.")
    parser.add_argument("--csv-uci", type=Path, default=ROOT_DIR / "data" / "phishing_dataset.csv")
    parser.add_argument("--csv-2", type=Path, default=None)
    parser.add_argument("--target-2", type=str, default=None)
    args = parser.parse_args()

    models_dir = ROOT_DIR / "models"
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    m1_path = models_dir / "ebm_uci_30.joblib"
    m2_path = models_dir / "ebm_dataset_2.joblib"

    if not m1_path.exists() or not m2_path.exists():
        raise FileNotFoundError(
            "Both 'models/ebm_uci_30.joblib' and 'models/ebm_dataset_2.joblib' are required. "
            "Run 'python src/train.py' first."
        )

    X_uci, y_uci = load_uci_phishing(str(args.csv_uci))
    csv_2 = args.csv_2 or find_second_csv(ROOT_DIR / "data", args.csv_uci)
    X_2, y_2, _ = load_custom_phishing_csv(csv_2, target_col=args.target_2)

    d1 = profile_and_score(
        bundle_path=m1_path,
        X=X_uci,
        y=y_uci,
        display_name="UCI Phishing (30-Feat)",
        citation="Mohammad et al. (2012)",
        feature_style="Discretized ternary (-1, 0, 1)",
    )
    d2 = profile_and_score(
        bundle_path=m2_path,
        X=X_2,
        y=y_2,
        display_name="PhiUSIIL (51-Feat)",
        citation="Prasad & Chandra (2024)",
        feature_style="Continuous + binary + categorical TLD",
    )

    plot_metrics_bar(d1, d2, results_dir / "cross_dataset_metrics.png")
    plot_confusion_matrices(d1, d2, results_dir / "cross_dataset_confusion_matrices.png")
    plot_top_drivers(d1, d2, results_dir / "cross_dataset_top_drivers.png")
    report_md = write_markdown_report(d1, d2, results_dir / "cross_dataset_report.md")

    # Save structured JSON summary (excluding raw numpy confusion matrix object)
    json_payload = {
        "uci_30": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d1.items()},
        "phiusiil_51": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d2.items()},
    }
    with open(results_dir / "cross_dataset_comparison.json", "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    print(report_md)
    print("Saved charts and report to:")
    print(" - results/cross_dataset_report.md")
    print(" - results/cross_dataset_metrics.png")
    print(" - results/cross_dataset_confusion_matrices.png")
    print(" - results/cross_dataset_top_drivers.png")


if __name__ == "__main__":
    main()