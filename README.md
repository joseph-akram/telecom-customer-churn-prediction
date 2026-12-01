# AI Driven Subscriber Retention and Revenue Protection System (SRPS) Company A PoC

Proof of concept developed for **GCI World 2026** focused on telecom subscriber churn prediction, decision threshold tuning, and annual revenue protection across 100K subscribers.

## Overview

Telecom operators face recurring revenue loss when high risk subscribers leave without timely intervention. This project presents an end to end churn prediction and retention targeting workflow designed around business profit rather than classification accuracy alone.

## Key Highlights

* **Dataset Scale:** 100K telecom subscribers evaluated for retention and revenue protection.
* **Feature Engineering:** 120 engineered features built inside leak free preprocessing pipelines.
* **Modeling and Profit Optimization:** `HistGradientBoosting` achieving `0.7025` ROC AUC, paired with threshold optimization (`0.30`) targeting an estimated `$3.48M` annual net profit lift.

## Repository Contents

* `Joseph_Akram.ipynb`: Google Colab and Jupyter notebook covering data exploration, 120 engineered features, modeling, and threshold profit evaluation.
* Raw proprietary datasets belonging to Company A are intentionally excluded from this public repository.

## Running the Project

1. Open `Joseph_Akram.ipynb` in **Google Colab** or a local **Jupyter / Python** environment.
2. Make sure standard Python data science libraries (`numpy`, `pandas`, `scikit-learn`) are installed.
3. Run the cells in order to inspect the pipeline and evaluation outputs.

## License

This repository is licensed under the **MIT License**. See the `LICENSE` file for full terms.
