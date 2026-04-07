# PrivNoise-Bench

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)

**PrivNoise-Bench** is the first benchmark specifically designed for evaluating Machine Learning robustness to **privacy-induced label noise** in conversion prediction. 

This repository contains the official implementation of the benchmark, noise simulation framework, and baseline evaluations as described in our AdKDD 2026 paper:

> **PrivNoise-Bench: A Benchmark for Evaluating ML Robustness to Privacy-Induced Label Noise in Conversion Prediction**

## 🌟 Key Features

Unlike standard symmetric label noise (e.g., random flips), privacy mechanisms produce structurally asymmetric noise—predominantly **one-sided false negatives** where true conversions are hidden rather than fabricated.

PrivNoise-Bench provides:
- **8 Privacy Noise Types**: Simulating ATT opt-out, Differential Privacy, SKAN delay, Aggregation, Cookie Expiry, IDFA loss, k-Anonymity, and Topics API.
- **8 Composite Profiles**: Realistic advertiser scenarios (e.g., `ios_user`, `chrome_2025`, `gdpr_strict`, `label_heavy`).
- **Standardized Evaluation**: 7 baseline methods evaluated across multiple metrics (AUC, LogLoss, ECE, F1) on two large-scale datasets (Criteo and Avazu).

## 🚀 Quick Start (Google Colab)

The easiest way to run the benchmark is via our interactive Colab notebooks:

| Dataset | Link |
|---------|------|
| **Criteo (Display Ads)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weizijing8-lang/PrivNoise-Bench/blob/main/notebooks/PrivNoise_Bench_v2.ipynb) |
| **Avazu (Mobile Ads)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weizijing8-lang/PrivNoise-Bench/blob/main/notebooks/PrivNoise_Bench_Avazu.ipynb) |

## 💻 Local Installation

```bash
git clone https://github.com/weizijing8-lang/PrivNoise-Bench.git
cd PrivNoise-Bench
pip install -r requirements.txt
```

*Note: For exact environment replication, you can use the provided `Dockerfile`.*

## 📊 Running the Benchmark

### 1. Criteo Dataset
The Criteo benchmark script automatically downloads the dataset and runs the evaluation:
```bash
python privnoise_bench_v2.py
```

### 2. Avazu Dataset
The Avazu benchmark script requires the dataset to be downloaded first:
```bash
python run_avazu_bench.py
```

## 📈 Baseline Results (Criteo `ios_user` Profile)

| Method | AUC ↑ | LogLoss ↓ | ECE ↓ |
|--------|-------|-----------|-------|
| VanillaCE | 0.709 | 0.893 | 0.226 |
| LabelSmoothing | 0.703 | 0.688 | 0.178 |
| CoTeaching | 0.609 | 1.740 | 0.223 |
| DivideMix | 0.705 | 0.872 | 0.224 |
| ConfidentLearning | 0.709 | 0.892 | 0.226 |
| DISC | 0.708 | 1.170 | 0.240 |
| **PU-Corrected** | **0.714** | **0.511** | **0.016** |

*See `results/` folder for full 3-seed evaluation logs across all 8 profiles.*

## 📁 Repository Structure

```text
PrivNoise-Bench/
├── privnoise_bench/          # Core library
│   ├── profiles.py           # Definition of the 8 composite noise profiles
│   ├── noise.py              # Implementation of the 8 privacy noise mechanisms
│   ├── analysis.py           # Evaluation metrics (AUC, ECE, LogLoss)
│   └── ...
├── notebooks/                # Interactive Colab notebooks
├── paper/                    # LaTeX source for the AdKDD 2026 paper
├── results/                  # Full experimental logs (JSON/TXT)
├── privnoise_bench_v2.py     # Main Criteo benchmark runner
└── run_avazu_bench.py        # Main Avazu benchmark runner
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

The Criteo dataset is subject to the CC-BY-NC-SA 4.0 license, and the Avazu dataset is subject to the CC0 1.0 Universal license.
