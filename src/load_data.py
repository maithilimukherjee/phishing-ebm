from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

TARGET_CANDIDATES = {"result", "label", "class", "status", "phishing", "target", "is_phishing", "type"}
RAW_TEXT_DROP_COLS = {"filename", "url", "urls", "uri", "domain", "title", "id", "index", "unnamed: 0"}


def find_second_csv(data_dir: Path, uci_path: Path) -> Path | None:
    candidates = [
        p for p in sorted(data_dir.glob("*.csv")) if p.resolve() != uci_path.resolve()
    ]
    return candidates[0] if candidates else None


def load_uci_phishing(csv_fallback: str = "data/phishing_dataset.csv") -> tuple[pd.DataFrame, pd.Series]:
    csv_path = Path(csv_fallback)
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        target_col = "Result" if "Result" in df.columns else df.columns[-1]
        X = df.drop(columns=[target_col])
        y = df[target_col]
    else:
        dataset = fetch_ucirepo(id=327)
        X = dataset.data.features.copy()
        y = dataset.data.targets.iloc[:, 0].copy()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([X, y.rename("Result")], axis=1).to_csv(csv_path, index=False)

    if set(y.dropna().unique()) == {-1, 1}:
        y = y.replace({-1: 0, 1: 1})

    return X, y.astype(int)


def load_custom_phishing_csv(
    csv_path: Path,
    target_col: str | None = None,
    invert_phiusiil_labels: bool = True,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    df = pd.read_csv(csv_path)

    if target_col is None:
        matched = [c for c in df.columns if c.strip().lower() in TARGET_CANDIDATES]
        target_col = matched[0] if matched else df.columns[-1]

    y = df[target_col].astype(int)

    # PhiUSIIL encodes 1 = Legitimate and 0 = Phishing; flip so 1 = Phishing across both datasets
    if invert_phiusiil_labels and set(y.unique()) == {0, 1}:
        y = 1 - y

    X = df.drop(columns=[target_col]).copy()
    dropped_cols = [c for c in X.columns if c.strip().lower() in RAW_TEXT_DROP_COLS]
    X.drop(columns=dropped_cols, inplace=True)

    for col in X.select_dtypes(include=["object", "string"]).columns:
        X[col] = X[col].fillna("unknown").astype(str)

    meta = {
        "file": csv_path.name,
        "target_col": target_col,
        "dropped_cols": dropped_cols,
        "positive_class_meaning": "1 = Phishing, 0 = Legitimate",
        "class_counts": y.value_counts().to_dict(),
    }
    return X, y, meta