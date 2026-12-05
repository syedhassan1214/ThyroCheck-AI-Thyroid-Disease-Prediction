# Thyroid Disease Prediction using Machine Learning

AI Group Project, The University of Lahore  
Instructors: Sir Asif Ahsan, Sir M. Ahsan Shakeel

| Member | SAP ID |
|---|---|
| Syed Hassan | 70149642 |
| Syed Hubdar Haider | 70147610 |

## Live dashboard
**https://syedhassan1214.github.io/ThyroCheck-AI-Thyroid-Disease-Prediction/**

A web dashboard (`index.html`) with the trained XGBoost model running fully in the browser (no server):
- **Predict**: patient form with live probability gauge, risk level and the factors behind each prediction
- **Model insights**: scorecard, ROC curves, confusion matrix, feature importance, cross-validation
- **Dataset**: class balance, age and sex distribution, missing values, lab medians
- Light/dark theme, works on mobile, prediction history with CSV export

`build_model.py` retrains the models from `thyroidDF.csv` with the same steps as the notebook and exports the model for the dashboard.

## Report and presentation
- [ThyroCheck_AI_Project_Report.pdf](ThyroCheck_AI_Project_Report.pdf): full project report
- [ThyroCheck_AI_Viva_Slides.pdf](ThyroCheck_AI_Viva_Slides.pdf): 8 slides for the project viva.

## Problem
Predict whether a patient has thyroid disease (1) or not (0) from age, sex, medical history and blood test results (TSH, T3, TT4, T4U, FTI).

## Dataset
- **Thyroid Disease Data** (`thyroidDF.csv`), Kaggle: https://www.kaggle.com/datasets/emmanuelfwerr/thyroid-disease-data
- 9,172 patients, 31 columns. Built from the UCI Thyroid Disease data (Garavan Institute).
- Original source: Quinlan, R. (1986). Thyroid Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5D010

## Method
1. Drop `patient_id` (identifier) and `TBG` (mostly missing).
2. Fill missing lab values with the median and missing sex with the mode.
3. Label-encode text columns; target `-` = no disease (0), any diagnosis = disease (1).
4. 80/20 stratified train/test split (`random_state=42`).
5. StandardScaler fitted on the training set only.
6. Train and compare Logistic Regression, Random Forest and XGBoost.
7. 5-fold cross-validation (F1) on the training set.

## Results (test set, 1,835 patients)

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression | 83.05% | 0.581 |
| Random Forest | 95.37% | 0.913 |
| **XGBoost** | **95.64%** | **0.917** |

Random Forest 5-fold CV F1: 0.926, 0.922, 0.904, 0.899, 0.920 (mean 0.914).

| Model comparison | Confusion matrix | Top 10 features |
|---|---|---|
| ![](model_comparison.png) | ![](confusion_matrix.png) | ![](top10_features.png) |

## How to run
1. Download `thyroidDF.csv` from the Kaggle link above.
2. Open `Thyroid_Disease_Prediction.ipynb` in Google Colab.
3. Runtime → Run all, and upload `thyroidDF.csv` when asked.
4. The last cell is the demo: answer the questions to get a prediction for a new patient. Wrong inputs (text for a number, out-of-range age, anything other than Yes/No) are asked again.

## Requirements
Python 3, pandas, scikit-learn, xgboost, matplotlib, seaborn (all preinstalled in Colab).

## Disclaimer
This is a student project for learning purposes. It is not a medical tool and must not be used for diagnosis.
