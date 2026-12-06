import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.load_data import find_second_csv, load_custom_phishing_csv, load_uci_phishing


def train_ebm_dataset(
    dataset_key: str,
    dataset_label: str,
    X: pd.DataFrame,
    y: pd.Series,
    models_dir: Path,
    interactions: int = 10,
    random_state: int = 42,
    extra_meta: dict | None = None,
) -> dict:
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    ebm = ExplainableBoostingClassifier(
        interactions=interactions,
        max_bins=256,
        outer_bags=8,
        inner_bags=0,
        learning_rate=0.01,
        max_rounds=5000,
        random_state=random_state,
        n_jobs=-1,
    )

    t0 = time.perf_counter()
    ebm.fit(X_train, y_train)
    train_seconds = round(time.perf_counter() - t0, 3)

    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / f"ebm_{dataset_key}.joblib"
    joblib.dump(
        {
            "model": ebm,
            "dataset_key": dataset_key,
            "dataset_label": dataset_label,
            "feature_names": list(X.columns),
            "n_features": int(X.shape[1]),
            "random_state": random_state,
            "train_seconds": train_seconds,
            "extra_meta": extra_meta or {},
        },
        artifact_path,
    )

    print(
        f"[{dataset_key}] ({dataset_label}) Trained on {len(X)} rows x {X.shape[1]} features "
        f"in {train_seconds}s -> {artifact_path.name}"
    )
    return {
        "dataset_key": dataset_key,
        "dataset_label": dataset_label,
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "train_seconds": train_seconds,
        "artifact": artifact_path.name,
        **(extra_meta or {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EBM on UCI and a second phishing dataset.")
    parser.add_argument("--csv-uci", type=Path, default=ROOT_DIR / "data" / "phishing_dataset.csv")
    parser.add_argument("--csv-2", type=Path, default=None, help="Path to second dataset CSV.")
    parser.add_argument("--target-2", type=str, default=None, help="Target column name in second CSV.")
    parser.add_argument("--interactions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models_dir = ROOT_DIR / "models"
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {}

    X_uci, y_uci = load_uci_phishing(str(args.csv_uci))
    summary["uci_30"] = train_ebm_dataset(
        dataset_key="uci_30",
        dataset_label="UCI Phishing (30 features)",
        X=X_uci,
        y=y_uci,
        models_dir=models_dir,
        interactions=args.interactions,
        random_state=args.seed,
    )

    csv_2 = args.csv_2 or find_second_csv(ROOT_DIR / "data", args.csv_uci)
    if csv_2 and csv_2.exists():
        X_2, y_2, meta_2 = load_custom_phishing_csv(csv_2, target_col=args.target_2)
        if meta_2["dropped_cols"]:
            print(f"[dataset_2] Dropped columns: {meta_2['dropped_cols']}")
        summary["dataset_2"] = train_ebm_dataset(
            dataset_key="dataset_2",
            dataset_label=csv_2.stem,
            X=X_2,
            y=y_2,
            models_dir=models_dir,
            interactions=args.interactions,
            random_state=args.seed,
            extra_meta=meta_2,
        )
    else:
        print("[dataset_2] No second CSV found in data/.")

    with open(results_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()