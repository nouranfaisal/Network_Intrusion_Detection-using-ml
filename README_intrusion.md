# 🛡️ Network Intrusion Detection System

> Binary classification of network connections as **normal** or **anomalous** using an end-to-end machine learning pipeline — from raw NSL-KDD features to optimized ensemble models.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Pipeline Summary](#pipeline-summary)
- [Results](#results)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Key Design Decisions](#key-design-decisions)

---

## Overview

Network intrusion detection is a foundational problem in cybersecurity — distinguishing legitimate network traffic from malicious activity in real time. This project builds a complete supervised ML pipeline on the **NSL-KDD** benchmark dataset, systematically comparing preprocessing strategies, feature selection methods, and a wide range of classifiers.

The pipeline covers:

- Exploratory data analysis and mixed-type encoding (OHE + Label Encoding + frequency encoding)
- Four outlier detection strategies empirically compared
- Correlation analysis and three feature selection methods
- Dimensionality reduction (PCA vs. LDA)
- Nine base classifiers benchmarked
- GridSearchCV hyperparameter tuning on the top 3 models
- Four ensemble methods (Bagging, Hard Voting, Soft Voting, Stacking)

---

## Dataset

The project uses the **NSL-KDD** dataset, a cleaned and deduplicated version of the KDD Cup 1999 intrusion detection benchmark. It comes pre-split into train and test files.

| File | Description |
|---|---|
| `Train_data.csv` | Training set (~25,000 samples) |
| `Test_data.csv` | Test set (held-out evaluation) |

### Feature Categories

| Category | Examples |
|---|---|
| Basic connection features | `duration`, `src_bytes`, `dst_bytes` |
| Protocol & service | `protocol_type` (tcp/udp/icmp), `service` (70+ types), `flag` |
| Content features | `land`, `wrong_fragment`, `urgent` |
| Traffic statistics | `count`, `srv_count`, `serror_rate`, `rerror_rate` |
| Host-based statistics | `dst_host_count`, `dst_host_srv_count`, `dst_host_serror_rate` |

**Target variable:** `class` — binary: `normal` (0) or `anomaly` (1)

### Encoding Strategy

The three categorical features require different approaches due to their cardinality:

| Feature | Unique Values | Encoding |
|---|---|---|
| `protocol_type` | 3 | One-hot encoding |
| `flag` | 11 | One-hot encoding |
| `service` | 70+ | Label encoding + frequency encoding |



---

## Pipeline Summary

```
Raw Data (Train_data.csv / Test_data.csv)
   │
   ├── EDA & Preprocessing
   │     ├── Shape, types, missing values inspection
   │     ├── Target encoding: normal→0, anomaly→1
   │     ├── OHE: protocol_type, flag
   │     ├── Label + frequency encoding: service
   │     └── Train/test feature alignment (fill_value=0)
   │
   ├── Outlier Detection (4 methods compared on train set)
   │     ├── IQR                → 4,298 rows  | Acc: 1.0000 | F1: 1.0000
   │     ├── Isolation Forest   → 19,145 rows | Acc: 0.9971 | F1: 0.9971
   │     ├── LOF ✅             → 19,145 rows | Acc: 0.9990 | F1: 0.9990
   │     └── Elliptic Envelope  → 19,145 rows | Acc: 0.9975 | F1: 0.9975
   │
   ├── Feature Selection (3 methods compared)
   │     ├── SelectKBest (χ²)
   │     ├── SelectPercentile (χ²)
   │     └── RFE ✅ (winner)
   │
   ├── Dimensionality Reduction
   │     ├── PCA (n ∈ {5, 10, 15, 20})
   │     └── LDA (1 component)
   │
   ├── Base Model Training (9 classifiers, default params)
   │
   ├── Hyperparameter Tuning (GridSearchCV, top 3 by F1, 5-fold CV)
   │
   └── Ensemble Methods
         ├── Bagging
         ├── Hard Voting
         ├── Soft Voting
         └── Stacking (LR meta-learner)
```

---

## Results

### Outlier Detection Comparison

| Method | Accuracy | F1 (weighted) | Rows Retained |
|---|---|---|---|
| IQR | **1.0000** | **1.0000** | 4,298 ⚠️ |
| **LOF** ✅ | 0.9990 | 0.9990 | **19,145** |
| Elliptic Envelope | 0.9975 | 0.9975 | 19,145 |
| Isolation Forest | 0.9971 | 0.9971 | 19,145 |
| No Removal | 0.9982 | 0.9982 | 20,153 |

**LOF** was selected: IQR's perfect score on the internal split is likely an artifact of removing ~79% of the training data — a severe overfitting risk. LOF retains 19,145 rows with only marginal performance difference.

### Baseline Performance Note

All models achieve very high scores (≥ 0.99) on this dataset, which is expected for NSL-KDD — a relatively clean benchmark with strong class separability. The focus of this pipeline is therefore on **methodology, reproducibility, and robust comparison**, rather than squeezing out the final fraction of a percent.

> 📊 Full ranked comparison chart available in notebook Section 13.

---

## Project Structure

```
.
├── intrusion_detection.ipynb   # Main notebook — full pipeline
├── Train_data.csv              # Training set (not included — see note)
├── Test_data.csv               # Test set (not included — see note)
└── README.md                   # This file
```

---

## Requirements

```
python >= 3.8
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
```

Install all dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

---

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/intrusion-detection.git
   cd intrusion-detection
   ```

2. Download the NSL-KDD dataset and place `Train_data.csv` and `Test_data.csv` in the root directory.

3. Launch Jupyter:
   ```bash
   jupyter notebook intrusion_detection.ipynb
   ```

4. Run all cells in order (`Kernel → Restart & Run All`).

---

## Key Design Decisions

- **LOF over IQR** — IQR's perfect score is misleading; it achieves it by discarding 79% of training data. LOF retains data volume with near-identical performance.
- **RFE for feature selection** — Outperforms filter-based methods (SelectKBest/SelectPercentile) because it accounts for feature interactions through the model itself.
- **`service` uses dual encoding** — Label encoding captures ordinality for tree models; frequency encoding adds a continuous signal. OHE was avoided due to the 70+ unique service types.
- **Safe handling of unseen test labels** — `transform_service_safe()` maps unknown service values in the test set to `-1` instead of raising an error, which is critical for real-world deployment robustness.
- **StandardScaler fit on train only** — Scaler is fit exclusively on `X_train` and applied to `X_test`, correctly preventing data leakage.
- **Weighted F1** used as primary metric — Appropriate for the class imbalance in real network traffic, where normal traffic dominates.
