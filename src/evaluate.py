import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.load_data import load_uci_phishing
from src.train import load_combined_45


def get_top_ebm_terms(ebm: ExplainableBoostingClassifier, top_k: int = 10) -> list[dict]:
    importances = ebm.term_importances()
    ranked_indices = np.argsort(importances)[::-1][:top_k]
    return [
        {
            "rank": rank + 1,
            "term": ebm.term_names_[idx],
            "mean_abs_score": round(float(importances[idx]), 5),
        }
        for rank, idx in enumerate(ranked_indices)
    ]


def run_10fold_cv(
    X: pd.DataFrame,
    y: pd.Series,
    interactions: int = 10,
    random_state: int = 42,
) -> dict:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state)
    accs, f1s, aucs = [], [], []

    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

        fold_model = ExplainableBoostingClassifier(
            interactions=interactions,
            max_bins=256,
            outer_bags=8,
            inner_bags=0,
            learning_rate=0.01,
            max_rounds=5000,
            random_state=random_state,
            n_jobs=-1,
        )
        fold_model.fit(X_tr, y_tr)
        preds = fold_model.predict(X_va)
        probs = fold_model.predict_proba(X_va)[:, 1]

        accs.append(accuracy_score(y_va, preds))
        f1s.append(f1_score(y_va, preds))
        aucs.append(roc_auc_score(y_va, probs))

    return {
        "cv_accuracy_mean": round(float(np.mean(accs) * 100), 2),
        "cv_accuracy_std": round(float(np.std(accs) * 100), 2),
        "cv_f1_mean": round(float(np.mean(f1s) * 100), 2),
        "cv_roc_auc_mean": round(float(np.mean(aucs) * 100), 2),
    }


def evaluate_artifact(
    artifact_path: Path,
    X: pd.DataFrame,
    y: pd.Series,
    skip_cv: bool = False,
) -> dict:
    bundle = joblib.load(artifact_path)
    ebm: ExplainableBoostingClassifier = bundle["model"]
    variant: str = bundle["variant"]
    random_state: int = bundle.get("random_state", 42)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_state,
    )

    t0 = time.perf_counter()
    y_pred = ebm.predict(X_test)
    y_prob = ebm.predict_proba(X_test)[:, 1]
    latency_ms_per_sample = ((time.perf_counter() - t0) / len(X_test)) * 1000

    cm = confusion_matrix(y_test, y_pred).tolist()
    holdout_metrics = {
        "accuracy_pct": round(float(accuracy_score(y_test, y_pred) * 100), 2),
        "precision_pct": round(float(precision_score(y_test, y_pred) * 100), 2),
        "recall_pct": round(float(recall_score(y_test, y_pred) * 100), 2),
        "f1_pct": round(float(f1_score(y_test, y_pred) * 100), 2),
        "roc_auc_pct": round(float(roc_auc_score(y_test, y_prob) * 100), 2),
        "latency_ms_per_sample": round(float(latency_ms_per_sample), 4),
        "confusion_matrix": cm,
    }

    cv_metrics = {}
    if not skip_cv:
        print(f"[{variant}] Running 10-fold stratified cross-validation...")
        cv_metrics = run_10fold_cv(
            X,
            y,
            interactions=len(ebm.interactions_) if hasattr(ebm, "interactions_") else 10,
            random_state=random_state,
        )

    top_terms = get_top_ebm_terms(ebm, top_k=10)

    print(
        f"[{variant}] Holdout Acc: {holdout_metrics['accuracy_pct']}% | "
        f"F1: {holdout_metrics['f1_pct']}% | Recall: {holdout_metrics['recall_pct']}% | "
        f"AUC: {holdout_metrics['roc_auc_pct']}%"
    )
    if cv_metrics:
        print(
            f"[{variant}] 10-Fold CV Acc: {cv_metrics['cv_accuracy_mean']}% "
            f"(+/- {cv_metrics['cv_accuracy_std']}%)"
        )

    return {
        "variant": variant,
        "n_features": int(X.shape[1]),
        "train_seconds": bundle.get("train_seconds"),
        "holdout": holdout_metrics,
        "cross_validation_10fold": cv_metrics,
        "top_10_terms": top_terms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained EBM phishing detection models.")
    parser.add_argument(
        "--csv-30",
        type=Path,
        default=ROOT_DIR / "data" / "phishing_dataset.csv",
        help="Path to the 30-feature UCI dataset CSV.",
    )
    parser.add_argument(
        "--csv-45",
        type=Path,
        default=ROOT_DIR / "data" / "phishing_45_features.csv",
        help="Path to the 45-feature combined phishing dataset CSV.",
    )
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip 10-fold CV and compute only 80/20 holdout metrics.",
    )
    args = parser.parse_args()

    models_dir = ROOT_DIR / "models"
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    benchmark_rows = []

    model_30_path = models_dir / "ebm_full_30.joblib"
    if model_30_path.exists():
        X_30, y_30 = load_uci_phishing(str(args.csv_30))
        res_30 = evaluate_artifact(model_30_path, X_30, y_30, skip_cv=args.skip_cv)
        all_results["full_30"] = res_30
        benchmark_rows.append(
            {
                "Model": "EBM (full_30)",
                "Features": 30,
                "Holdout_Accuracy_%": res_30["holdout"]["accuracy_pct"],
                "Precision_%": res_30["holdout"]["precision_pct"],
                "Recall_%": res_30["holdout"]["recall_pct"],
                "F1_%": res_30["holdout"]["f1_pct"],
                "ROC_AUC_%": res_30["holdout"]["roc_auc_pct"],
                "CV10_Accuracy_%": res_30["cross_validation_10fold"].get("cv_accuracy_mean", "N/A"),
                "Latency_ms_per_sample": res_30["holdout"]["latency_ms_per_sample"],
            }
        )

    model_45_path = models_dir / "ebm_combined_45.joblib"
    if model_45_path.exists() and args.csv_45.exists():
        X_45, y_45 = load_combined_45(args.csv_45)
        res_45 = evaluate_artifact(model_45_path, X_45, y_45, skip_cv=args.skip_cv)
        all_results["combined_45"] = res_45
        benchmark_rows.append(
            {
                "Model": "EBM (combined_45)",
                "Features": int(X_45.shape[1]),
                "Holdout_Accuracy_%": res_45["holdout"]["accuracy_pct"],
                "Precision_%": res_45["holdout"]["precision_pct"],
                "Recall_%": res_45["holdout"]["recall_pct"],
                "F1_%": res_45["holdout"]["f1_pct"],
                "ROC_AUC_%": res_45["holdout"]["roc_auc_pct"],
                "CV10_Accuracy_%": res_45["cross_validation_10fold"].get("cv_accuracy_mean", "N/A"),
                "Latency_ms_per_sample": res_45["holdout"]["latency_ms_per_sample"],
            }
        )

    with open(results_dir / "ebm_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    if benchmark_rows:
        pd.DataFrame(benchmark_rows).to_csv(results_dir / "ebm_benchmark_table.csv", index=False)
        print(f"Saved metrics to {results_dir / 'ebm_metrics.json'} and {results_dir / 'ebm_benchmark_table.csv'}")


if __name__ == "__main__":
    main()