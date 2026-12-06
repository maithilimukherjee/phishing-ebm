# Cross-Dataset EBM Comparison: UCI Phishing Websites vs. PhiUSIIL

## 1. Dataset Structural Comparison

| Dimension | UCI Phishing (30-Feat) | PhiUSIIL (51-Feat) |
| :--- | :--- | :--- |
| **Reference** | Mohammad et al. (2012) | Prasad & Chandra (2024) |
| **Total Instances** | 11,055 | 235,795 |
| **Train / Holdout Split (80/20)** | 8,844 / 2,211 | 188,636 / 47,159 |
| **Model Input Features** | 30 | 51 |
| **Feature Representation** | Discretized ternary (-1, 0, 1) | Continuous + binary + categorical TLD |
| **Class Balance (Phishing / Legit)** | 6,157 (55.69%) / 4,898 | 100,945 (42.81%) / 134,850 |

## 2. Holdout Classification & Efficiency Comparison

| Metric | UCI Phishing (30-Feat) | PhiUSIIL (51-Feat) | Delta (PhiUSIIL - UCI) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 94.66% | 100.00% | +5.34% |
| **Precision (Phishing)** | 94.34% | 100.00% | +5.66% |
| **Recall (Phishing)** | 96.18% | 100.00% | +3.82% |
| **F1-Score** | 95.25% | 100.00% | +4.75% |
| **ROC-AUC** | 99.08% | 100.00% | +0.92% |
| **False Positive Rate (FPR)** | 7.24% | 0.00% | -7.24% |
| **False Negative Rate (FNR)** | 3.82% | 0.00% | -3.82% |
| **Training Time** | 17.27s | 69.58s | +52.31s |
| **Inference Latency / URL** | 0.0073 ms | 0.0035 ms | -0.00 ms |

## 3. Top 10 Global EBM Risk Drivers (Feature & Interaction Comparison)

| Rank | UCI Phishing (30-Feat) Term | Score | PhiUSIIL (51-Feat) Term | Score |
| :---: | :--- | :---: | :--- | :---: |
| 1 | `url_of_anchor` | 2.2518 | `URLSimilarityIndex` | 15.1905 |
| 2 | `prefix_suffix` | 2.1633 | `LineOfCode` | 10.1597 |
| 3 | `sslfinal_state` | 1.7487 | `IsHTTPS` | 9.0178 |
| 4 | `web_traffic` | 0.6743 | `NoOfSubDomain` | 2.0948 |
| 5 | `having_ip_address` | 0.6695 | `NoOfSelfRef` | 0.8903 |
| 6 | `links_pointing_to_page` | 0.6608 | `LargestLineLength` | 0.8109 |
| 7 | `links_in_tags` | 0.6214 | `NoOfImage` | 0.8066 |
| 8 | `having_sub_domain` | 0.6137 | `TLD` | 0.8047 |
| 9 | `dnsrecord` | 0.5747 | `NoOfExternalRef` | 0.7767 |
| 10 | `sfh` | 0.4711 | `HasSocialNet` | 0.6689 |

- **Pairwise Interactions in Top 10:** 0/10 for UCI Phishing (30-Feat) vs. 0/10 for PhiUSIIL (51-Feat).
