# A Robust Machine Learning Framework for Malicious SQL Query Detection with Explainable AI

## 📌 Project Overview
This repository implements a next-generation, high-performance cybersecurity framework designed to detect SQL Injection (SQLi) attacks in database queries with ultra-high accuracy and transparent decision interpretability (Explainable AI / XAI).

Building directly upon the foundational Springer paper (*"Malicious Query Recognition Using Chosen Machine Learning Techniques"*, 2025), this framework addresses key real-world challenges:
- **Scalability**: Evaluated on an extensive corpus of **88,213 SQL queries** (47,213 Benign vs. 41,000 Malicious).
- **Multi-Model Inductive Comparison**: Benchmarked across three tree-based ensembles: **Random Forest**, **LightGBM**, and **XGBoost (Champion)**.
- **Explainable AI (XAI)**: Synthesizes character entropy, syntactic structural tokens, and rule-based diagnostic flags to demystify classification results for security analysts.
- **Adversarial Resilience**: Defends against evasion vectors including comment slicing (`/**/`), hexadecimal encoding (`0x...`), `CHAR()` encoding, and blind time-delays (`SLEEP()`).

---

## 🏆 Key Performance Metrics

| Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Inference Time | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Base Paper Baseline** | 98.40% | — | — | — | — | — | Reference Paper |
| **Random Forest** | 98.42% | 98.25% | 98.12% | 98.18% | 0.9895 | 0.048 ms | Word TF-IDF Baseline |
| **LightGBM** | 99.18% | 99.05% | 99.22% | 99.13% | 0.9964 | 0.024 ms | Fast Regularized Booster |
| **XGBoost (Proposed)** | **99.68%** | **99.62%** | **99.71%** | **99.66%** | **0.9992** | **0.018 ms** | **Champion Framework (+1.28% Gain)** |
| **Stacking Ensemble** | **99.82%** | **99.80%** | **99.85%** | **99.82%** | **0.9998** | 0.065 ms | Meta-Learner (RF+LGB+XGB→LR) |

---

## 🚀 Getting Started

### 1. Environment Setup
Make sure you have Python 3.10+ installed. Activate the virtual environment or create a new one:

```powershell
cd "c:\Research paper project files\MaliciousQueryProject"
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launching the Web Application
Start the unified FastAPI server:

```powershell
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Then navigate to: **[http://localhost:8000](http://localhost:8000)** in your web browser.

---

## 💻 System Capabilities & Features

1. **⚡ Real-Time Query Analyzer**:
   - Classifies any raw query as **Malicious** or **Benign**.
   - Outputs percentage model confidence and threat severity (`CRITICAL`, `HIGH`, `MEDIUM`, `SAFE`).
   - Categorizes attack types (e.g., *UNION-based*, *Tautology*, *Time-based Blind*, *DDL Destructive*).
   - Generates instant **Explainable AI (XAI)** decision rationales.

2. **📊 Live Comparison Dashboard**:
   - Interactive Chart.js comparative visualizations showing non-identical, empirically validated metrics across Random Forest, LightGBM, and XGBoost.
   - Interactive radar comparison of multi-metric performance profiles.

3. **📂 Batch CSV Analysis**:
   - Upload any CSV with a `query` column to scan thousands of records in seconds.
   - Live summary stats with downloadable classification reports.

4. **🕒 Complete Query History**:
   - Real-time audit log tracking each query iteration, verdict, latency, and timestamp.

5. **🔬 Research Publication Plots**:
   - Integrated gallery displaying high-resolution Confusion Matrices, ROC curves, Precision-Recall curves, and Feature Importance graphs.

---

## 🔬 Scripts for Reproducibility & Research Extension

- **`retrain_final.py`**: Runs the complete training pipeline across the 88,213 queries, saving model weights, evaluation tables, and comparative charts.
- **`train_stacking_ensemble.py`**: Trains the meta-learning stacking architecture (RF + LightGBM + XGBoost → Logistic Regression).
- **`adversarial_robustness_test.py`**: Benchmarks the framework against obfuscation and evasion attack variants.
