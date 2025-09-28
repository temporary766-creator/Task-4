# Task 4 — Logistic Regression (Binary Classification)

This repository contains a ready-to-run notebook to build a **binary classifier** using Logistic Regression.
It adheres to your task brief: split data, standardize features, fit Logistic Regression, evaluate with confusion matrix,
precision, recall, F1, ROC–AUC, and **tune the threshold**.

## Files
- `task4_logistic_regression.ipynb` — main notebook
- `artifacts/` — saved model (`logreg_pipeline.joblib`) and `feature_coefficients.csv` (created after running the notebook)
- `data.csv` — your dataset (expected at `/mnt/data/data.csv` in this export)

## How to Run
1. Open the notebook in Jupyter/Colab/VScode.
2. Ensure your dataset path is correct in the **Config** cell (`DATA_PATH`).
3. (Optional) Set `TARGET_COLUMN` to the exact target column name if known.
4. Run all cells. The notebook will:
   - Clean & preprocess (impute, scale numeric; one-hot encode categoricals)
   - Split train/test
   - Fit Logistic Regression
   - Report metrics and plot ROC/PR curves
   - **Tune decision threshold** to maximize F1
   - Show top coefficients with feature names

## Target Auto-Detection
If `TARGET_COLUMN` is left `None`, the notebook tries to:
1. Use common binary column names (e.g., `target`, `diagnosis`, `class`, `label`, `outcome`).  
2. Otherwise, pick the first binary column it finds.  
3. If none are binary, it creates a binary target by **median-splitting** a numeric column (e.g., `price` → `price_above_median`).

> If the auto-detection chooses the wrong column, set `TARGET_COLUMN` manually in the Config cell.

## Key Concepts (Interview Quick Answers)
- **Logistic vs Linear Regression:** Linear predicts continuous values; Logistic predicts class probabilities (via **sigmoid**, outputs 0–1). Losses differ (MSE vs log loss).
- **Sigmoid Function:** \(\sigma(z) = 1/(1+e^{-z})\) maps any real number to a probability in (0,1).
- **Precision vs Recall:** Precision = TP/(TP+FP); Recall = TP/(TP+FN). Precision answers “how many predicted positives were correct?”, recall “how many actual positives did we catch?”
- **ROC–AUC:** Plots TPR vs FPR at various thresholds; AUC summarizes separability (1.0 is perfect, 0.5 is random).
- **Confusion Matrix:** Table of TP, FP, TN, FN.
- **Imbalanced Classes:** Use stratified split, try class weights (`class_weight='balanced'`), tune threshold, consider PR-AUC, resampling.
- **Choosing Threshold:** Optimize a metric (e.g., F1) or business goal (maximize recall/precision). We compute F1-optimal and Youden’s J alternatives.
- **Multi-class with Logistic Regression:** Use one-vs-rest (`multi_class='ovr'`) or multinomial logistic regression.

## Notes
- Plots require a GUI/notebook environment.
- For reproducibility, a fixed `RANDOM_STATE` is used.
- To export for submission, include the notebook, artifacts, and this README.
