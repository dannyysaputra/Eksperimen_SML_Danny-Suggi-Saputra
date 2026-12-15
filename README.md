# Eksperimen_SML_Danny-Suggi-Saputra

Bank account opening **fraud detection** - experimentation and automated preprocessing.
Part of an end-to-end MLOps project (Dicoding "Membangun Sistem Machine Learning").

## Problem
Fraudsters open bank accounts with fake or stolen identities and use them for scams and money laundering.
The goal is to flag fraudulent applications at sign-up. The data is highly imbalanced (~1.1% fraud) and drifts over time.

## Structure
```
.github/workflows/preprocessing.yml        # CI: re-run preprocessing on every change
baf_raw/baf_sample.csv                     # 100k stratified sample of BAF Base.csv
preprocessing/
  Eksperimen_Danny-Suggi-Saputra.ipynb     # manual experiment: loading, EDA, preprocessing
  automate_Danny-Suggi-Saputra.py          # same steps as reusable functions
  baf_preprocessing/                       # output: train.csv, test.csv, preprocess_params.json
```

## Preprocessing steps
1. Drop duplicates and the constant column `device_fraud_count`
2. Temporal split: months 0-5 train, months 6-7 test (no future leakage)
3. Negative values = missing -> missing-indicator features + train median imputation
4. Outlier clipping to train 1st-99th percentile
5. One-hot encoding of 5 categorical columns
6. Standard scaling of continuous features (fit on train only)

Run locally:
```bash
pip install -r requirements.txt
python preprocessing/automate_Danny-Suggi-Saputra.py
```

## AI usage disclosure
Built with AI-assisted development (Claude Code), in line with Dicoding Academy's AI-use guidelines.
The AI drafted code and documentation; every step was reviewed and approved by the author, and the
results were validated (the notebook runs end-to-end without errors, and the automated script output
was checked to be identical to the notebook output). Commits made with AI assistance carry a
`Co-Authored-By` trailer.

## Dataset & license
Bank Account Fraud Dataset Suite (NeurIPS 2022), Feedzai -
https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022

Jesus, S. et al. (2022). *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation*. NeurIPS 2022.

The sample in `baf_raw/` and the derived files in `preprocessing/baf_preprocessing/` are redistributed under
**CC BY-NC-SA 4.0** (https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial use only.
