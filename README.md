# Phishing URL Detection & Glass-Box Risk Analysis with Explainable Boosting Machines (EBM)

Glass-box phishing detection and risk analysis pipeline built with **Microsoft InterpretML (`ExplainableBoostingClassifier`)**, benchmarking the **UCI Phishing Websites** dataset (UCI ID 327; 11,055 instances, 30 features) against the **PhiUSIIL Phishing URL** dataset (`Phishing_URL_Dataset.csv`; 235,795 instances, 51 features after schema normalization).

## Key Findings

* **30-Feature UCI Benchmark (`uci_30`):** EBM achieves **94.66% holdout accuracy**, **94.34% precision**, **96.18% recall**, **95.25% F1-score**, and **99.08% ROC-AUC** (`7.24%` FPR, `3.82%` FNR) with **0.0073 ms/URL** inference latency, led globally by `url_of_anchor` (`2.2518`), `prefix_suffix` (`2.1633`), and `sslfinal_state` (`1.7487`).
* **51-Feature PhiUSIIL Benchmark (`dataset_2`):** Normalizing PhiUSIIL labels (`1 = Legitimate`, `0 = Phishing` in the raw file) to `1 = Phishing` and dropping raw text identifiers (`FILENAME`, `URL`, `Domain`, `Title`) while retaining `TLD` yields **100.00% holdout accuracy** across precision, recall, F1, and ROC-AUC (`0.0035 ms/URL`), driven strongly by `URLSimilarityIndex` (`15.1905`), `LineOfCode` (`10.1597`), and `IsHTTPS` (`9.0178`).
* **Glass-Box vs. Black-Box Trade-off:** On discretized ternary (`-1, 0, 1`) UCI features, EBM trails multi-feature tree ensembles and neural networks by roughly 2.5% in raw accuracy (compared to **97.11%** for XGBoost and **97.33%** for ANN on `full_30`, and **97.56%** for FilteredClassifier Random Forest on the 45-feature pipeline) while providing native additive log-odds feature contributions and sub-millisecond scoring without post-hoc surrogate explainers.

## Cross-Dataset Comparison Summary

| Metric | UCI Phishing (30-Feat) | PhiUSIIL (51-Feat) | Delta (PhiUSIIL - UCI) |
| :--- | :---: | :---: | :---: |
| **Total Instances (80/20 Test)** | 11,055 (2,211) | 235,795 (47,159) | +224,740 (+44,948) |
| **Holdout Accuracy** | 94.66% | 100.00% | +5.34% |
| **Precision (Phishing)** | 94.34% | 100.00% | +5.66% |
| **Recall (Phishing)** | 96.18% | 100.00% | +3.82% |
| **F1-Score** | 95.25% | 100.00% | +4.75% |
| **ROC-AUC** | 99.08% | 100.00% | +0.92% |
| **False Positive Rate (FPR)** | 7.24% | 0.00% | -7.24% |
| **False Negative Rate (FNR)** | 3.82% | 0.00% | -3.82% |
| **Training Time** | 17.27s | 69.58s | +52.31s |
| **Inference Latency / URL** | 0.0073 ms | 0.0035 ms | -0.0038 ms |

## Repository Structure

```text
C:\dev\phishing-ebm\
├── data\
│   ├── phishing_dataset.csv          # Cached 11,055-row UCI dataset (ID 327)
│   └── Phishing_URL_Dataset.csv      # 235,795-row PhiUSIIL dataset
├── models\
│   ├── ebm_uci_30.joblib             # Trained EBM artifact for UCI (30 features)
│   └── ebm_dataset_2.joblib          # Trained EBM artifact for PhiUSIIL (51 features)
├── results\
│   ├── train_summary.json            # Training metadata and wall-clock runtimes
│   ├── ebm_metrics.json              # Detailed metrics and top-10 EBM terms
│   ├── ebm_dataset_comparison.csv    # Tabular benchmark export
│   ├── cross_dataset_report.md       # Generated Markdown comparison report
│   ├── cross_dataset_comparison.json # Structured cross-dataset comparison payload
│   ├── cross_dataset_metrics.png     # Grouped performance bar chart
│   ├── cross_dataset_confusion_matrices.png
│   └── cross_dataset_top_drivers.png
├── src\
│   ├── __init__.py
│   ├── load_data.py                  # UCI loader, custom CSV loader, label polarity fix
│   ├── train.py                      # Stratified 80/20 EBM training pipeline
│   ├── evaluate.py                   # Holdout & 10-fold CV evaluation script
│   ├── compare.py                    # Cross-dataset comparison report & chart generator
│   └── explain.py                    # Global importance & per-URL log-odds breakdown
├── requirements.txt
└── README.md
```

## Environment Setup & Windows Application Control Notes

Keep the project outside OneDrive-synced folders (for example at `C:\dev\phishing-ebm`) so Windows Application Control does not block native `.pyd` and `.dll` binaries (`pandas`, `numpy`, `libebm`):

```powershell
cd C:\dev\phishing-ebm
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Get-ChildItem -Path ".\.venv\Lib\site-packages" -Recurse -Include *.pyd,*.dll | Unblock-File
```

> **Tip:** If Windows Application Control blocks `.exe` shims inside `.venv\Scripts\`, invoke module entry points directly (`python -m pip ...`, `python -m pytest ...`).

## Usage

```powershell
# 1. Train EBM on both datasets
python src/train.py

# 2. Evaluate holdout metrics (and full 10-fold CV when needed)
python src/evaluate.py --skip-cv
python src/evaluate.py

# 3. Generate cross-dataset comparison report and charts
python src/compare.py

# 4. Generate global and per-URL risk breakdown artifacts
python src/explain.py
```

## References

* Mohammad, R., & McCluskey, L. (2012). *Phishing Websites* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
* Mohammad, R., Thabtah, F., & McCluskey, L. (2012). An assessment of features related to phishing websites using an automated technique. *International Conference for Internet Technology and Secured Transactions*. https://doi.org/10.1109/ICITST.2012.6473497
* Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse phishing URL dataset. *Computers & Security* / UCI Machine Learning Repository.
* Alazaidah, R., et al. (2024). Website phishing detection using machine learning techniques. *Journal of Statistics Applications & Probability*, 13(1), 119–129. https://doi.org/10.18576/jsap/130108
* Shahrivari, V., Darabi, M. M., & Izadi, M. (2020). Phishing detection using machine learning techniques. *arXiv*. https://doi.org/10.48550/arXiv.2009.11116
* Nouri, H., & InterpretML Contributors. *InterpretML: Explainable Boosting Machine (EBM)* (`ExplainableBoostingClassifier`). https://interpret.ml/