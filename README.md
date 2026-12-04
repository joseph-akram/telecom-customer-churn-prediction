<div align="center">

# 📡 AI Driven Subscriber Retention and Revenue Protection System (SRPS)

**Company A Proof of Concept | GCI World 2026**

*An end to end, leak free machine learning pipeline engineered across 100,000 telecom subscribers using 120 behavioral and usage features, `HistGradientBoosting` (`0.7025 ROC AUC`), and profit optimal threshold tuning (`0.30`) targeting an estimated `$3.48M` annual net profit lift.*

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-HistGradientBoosting-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![ROC AUC](https://img.shields.io/badge/ROC_AUC-0.7025-2EA44F?style=for-the-badge)](#performance-and-business-impact)
[![Profit Lift](https://img.shields.io/badge/Est._Profit_Lift-%243.48M-00897B?style=for-the-badge)](#performance-and-business-impact)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Joseph_Akram-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/josephakram)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

[Overview](#-overview) · [Key Features](#-key-features) · [System Architecture](#-system-architecture) · [Feature Engineering](#-feature-engineering-120-features) · [Performance & Impact](#-performance-and-business-impact) · [How to Run](#-how-to-run) · [Project Structure](#-project-structure) · [LinkedIn](https://www.linkedin.com/in/josephakram) · [Author](#-author)

</div>

---

## 📖 Overview

**AI Driven Subscriber Retention and Revenue Protection System (SRPS)** is a proof of concept developed for **GCI World 2026** to address recurring telecom revenue loss caused by subscriber churn.

Telecom operators face substantial financial attrition when high risk subscribers leave without timely intervention. Traditional churn models focus primarily on classification accuracy rather than retention economics, where intervention costs, offer incentives, and subscriber lifetime value shape real business outcomes. SRPS combines **120 engineered features**, **leak free preprocessing pipelines**, and **decision threshold tuning (`0.30`)** to prioritize high value retention actions and protect annual revenue across **100,000 subscribers**.

It is built to serve three core use cases:
* **Telecom Retention and Growth Teams** identifying at risk subscribers early to target retention campaigns where net margin impact is strongest.
* **Machine Learning and Data Science Practitioners** examining a practical churn modeling workflow that bridges statistical metrics with financial threshold selection.
* **Commercial and Strategy Stakeholders** evaluating churn risk trade offs, intervention targeting, and estimated annual revenue protection.

---

## ✨ Key Features

### 🧠 Core Machine Learning and Retention Engine
* **Leak Free Preprocessing Pipelines:** Feature transformations and encoding steps are constructed inside leak free pipelines so validation and evaluation metrics remain strictly isolated from training data.
* **120 Engineered Subscriber Features:** Captures usage patterns, tenure and engagement signals, billing or plan behavior, and churn risk indicators across **100,000 telecom subscribers**.
* **Gradient Boosted Classification:** Uses `HistGradientBoostingClassifier` to capture non linear relationships and interactions across high dimensional tabular features efficiently.
* **Profit Oriented Threshold Tuning (`0.30`):** Adjusts the decision cutoff from a default threshold to `0.30` to align churn intervention with net profit protection, targeting an estimated **`$3.48M`** annual net profit lift.

### 🛠️ Operational Capabilities
| Component | Description |
| :--- | :--- |
| **End to End Notebook (`Joseph_Akram.ipynb`)** | Complete workflow covering exploratory analysis, 120 engineered features, model training, and threshold profit evaluation. |
| **Churn Risk Scoring (`0.7025 ROC AUC`)** | Ranks subscriber churn likelihood across 100K accounts to separate high risk attrition candidates from low risk users. |
| **Threshold Economics (`0.30` Cutoff)** | Evaluates decision threshold trade offs to maximize estimated annual net profit (`$3.48M` target lift). |
| **Data Governance & Privacy** | Excludes raw proprietary datasets belonging to Company A from the public repository while preserving reproducible code structure. |

---

## 🏗️ System Architecture

```text
┌─────────────────────────┐     ┌──────────────────────────────┐     ┌────────────────────────────────┐
│  100K Subscriber Data   │ ──▶ │  Leak Free Feature Pipeline  │ ──▶ │   HistGradientBoosting         │
│  (Company A PoC)        │     │  (120 Engineered Features)   │     │   (0.7025 ROC AUC)             │
└─────────────────────────┘     └──────────────────────────────┘     └───────────────┬────────────────┘
                                                                                     │
┌─────────────────────────┐     ┌──────────────────────────────┐                     ▼
│  Targeted Retention &   │ ◀── │  Decision Threshold Tuning   │ ◀── ┌────────────────────────────────┐
│  $3.48M Est. Profit Lift│     │  (0.30 Optimal Cutoff)       │     │  Subscriber Churn Probabilities│
└─────────────────────────┘     └──────────────────────────────┘     └────────────────────────────────┘
```

---

## 🧪 Feature Engineering (120 Features)

The workflow transforms raw subscriber records into **120 engineered features** inside leak free preprocessing pipelines across four analytical dimensions:

| # | Feature Dimension | Signals and Behavioral Patterns Captured |
| :- | :--- | :--- |
| **1** | **Usage and Activity Trends** | Service consumption levels, engagement shifts, and behavioral changes preceding churn. |
| **2** | **Account Tenure and Lifecycle** | Subscription duration, lifecycle stage indicators, and retention sensitivity across cohorts. |
| **3** | **Plan, Billing, and Value Signals** | Recurring revenue exposure, pricing or tier dynamics, and financial value at risk per subscriber. |
| **4** | **Relative and Interaction Features** | Ratios, aggregations, and non linear feature interactions engineered for tree based splits. |

---

## 📊 Performance and Business Impact

* **Model Discrimination:** Achieves **`0.7025 ROC AUC`** across **100,000 telecom subscribers** using `HistGradientBoosting` with 120 engineered features.
* **Threshold Optimization (`0.30`):** Tuning the classification threshold to **`0.30`** targets an estimated **`$3.48M` annual net profit lift** by prioritizing retention actions on high value, churn prone subscribers.
* **Leak Free Validation:** Built around leak free preprocessing pipelines to avoid optimistic bias during model evaluation and threshold selection.

---

## 🚀 How to Run

### Prerequisites
* Python `3.9+`
* Standard data science libraries: `numpy`, `pandas`, `scikit-learn` (or Google Colab)

### 1. Clone the Repository
```bash
git clone [https://github.com/joseph-akram/subscriber-retention-revenue-protection.git](https://github.com/joseph-akram/subscriber-retention-revenue-protection.git)
cd subscriber-retention-revenue-protection
```

### 2. Install Dependencies (Local Environment)
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install numpy pandas scikit-learn jupyter
```

### 3. Open and Execute `Joseph_Akram.ipynb`
1. Open `Joseph_Akram.ipynb` in **Google Colab** or a local **Jupyter / Python** environment.
2. Ensure `numpy`, `pandas`, and `scikit-learn` are available in your environment.
3. Run the cells sequentially from top to bottom to inspect data exploration, the 120 feature pipeline, `HistGradientBoosting` performance (`0.7025 ROC AUC`), and threshold profit evaluation at `0.30`.

> **Note on Data:** Raw proprietary datasets belonging to Company A are intentionally excluded from this public repository.

---

## 📂 Project Structure

```text
subscriber-retention-revenue-protection/
├── Joseph_Akram.ipynb              # Exploration, 120 engineered features, HGB modeling & 0.30 threshold analysis
├── LICENSE                         # MIT License
└── README.md                       # Project documentation
```

---

## 🛠️ Built With

* **[Python 3](https://www.python.org/)** — Core language for data pipelines and modeling.
* **[Scikit Learn](https://scikit-learn.org/)** — `HistGradientBoostingClassifier`, preprocessing pipelines, and ROC AUC evaluation.
* **[NumPy](https://numpy.org/) and [Pandas](https://pandas.pydata.org/)** — Tabular data manipulation and engineering across 120 features and 100K subscribers.
* **[Jupyter](https://jupyter.org/) / [Google Colab](https://colab.research.google.com/)** — Interactive notebook environment for execution and inspection.

---

## ⚠️ Disclaimer

This repository presents a proof of concept developed for **GCI World 2026** using Company A context for analytical and demonstration purposes. Raw proprietary datasets belonging to Company A are excluded from this repository, and financial figures such as the estimated `$3.48M` annual net profit lift reflect model threshold analysis rather than guaranteed production returns.

---

## 🤝 Contributing

Contributions, issues, and improvements are welcome!
1. Fork the repository.
2. Create your feature branch (`git checkout -b feature/threshold-sensitivity`).
3. Commit your changes (`git commit -m 'Add threshold sensitivity analysis'`).
4. Push to the branch (`git push origin feature/threshold-sensitivity`).
5. Open a Pull Request.

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for full terms.

---

## 👤 Author

**Joseph Akram**
* **GitHub:** [@joseph-akram](https://github.com/joseph-akram)
* **LinkedIn:** [linkedin.com/in/josephakram](https://www.linkedin.com/in/josephakram)

If this project sparked an idea, helped your workflow, or caught your eye, drop a ⭐ on the repo and hit **Follow** for more builds in machine learning and revenue analytics.
