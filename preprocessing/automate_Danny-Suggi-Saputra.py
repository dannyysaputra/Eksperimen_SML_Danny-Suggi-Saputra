"""Automated preprocessing for the Bank Account Fraud (BAF) dataset.

Mirrors the steps in Eksperimen_Danny-Suggi-Saputra.ipynb so the output is
identical, but packaged as reusable functions:

    python automate_Danny-Suggi-Saputra.py \
        --input ../baf_raw/baf_sample.csv --output baf_preprocessing
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

TARGET = "fraud_bool"
TIME_COL = "month"
TRAIN_MAX_MONTH = 5  # months 0-5 -> train, 6-7 -> test
CONSTANT_COLS = ["device_fraud_count"]
CAT_COLS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
MISSING_COLS = [
    "prev_address_months_count", "current_address_months_count",
    "bank_months_count", "session_length_in_minutes",
    "device_distinct_emails_8w", "intended_balcon_amount",
]
CLIP_COLS = [
    "income", "name_email_similarity", "prev_address_months_count", "current_address_months_count",
    "days_since_request", "intended_balcon_amount", "zip_count_4w", "velocity_6h", "velocity_24h",
    "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w", "credit_risk_score",
    "bank_months_count", "proposed_credit_limit", "session_length_in_minutes",
]
SCALE_COLS = CLIP_COLS + ["customer_age"]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows and constant columns."""
    return df.drop_duplicates().reset_index(drop=True).drop(columns=CONSTANT_COLS)


def temporal_split(df: pd.DataFrame):
    train = df[df[TIME_COL] <= TRAIN_MAX_MONTH].drop(columns=[TIME_COL]).reset_index(drop=True)
    test = df[df[TIME_COL] > TRAIN_MAX_MONTH].drop(columns=[TIME_COL]).reset_index(drop=True)
    return train, test


def fit_transform(train: pd.DataFrame, test: pd.DataFrame):
    """Fit every statistic on train only, apply to both. Returns (train, test, params)."""
    train, test = train.copy(), test.copy()

    # Missing values: negative = missing -> indicator + train median
    medians = {}
    for c in MISSING_COLS:
        for part in (train, test):
            part[f"{c}_missing"] = (part[c] < 0).astype(int)
            part[c] = part[c].where(part[c] >= 0, np.nan)
        medians[c] = float(train[c].median())
        train[c] = train[c].fillna(medians[c])
        test[c] = test[c].fillna(medians[c])

    # Outliers: clip to train 1st-99th percentile
    bounds = {c: (float(train[c].quantile(0.01)), float(train[c].quantile(0.99))) for c in CLIP_COLS}
    for c, (lo, hi) in bounds.items():
        train[c] = train[c].clip(lo, hi)
        test[c] = test[c].clip(lo, hi)

    # Binning: customer_age is already decade-binned at source (kept as is)

    # One-hot encoding, test aligned to train columns
    train = pd.get_dummies(train, columns=CAT_COLS, dtype=int)
    test = pd.get_dummies(test, columns=CAT_COLS, dtype=int)
    test = test.reindex(columns=train.columns, fill_value=0)

    # Standardisation
    scaler = StandardScaler()
    train[SCALE_COLS] = scaler.fit_transform(train[SCALE_COLS])
    test[SCALE_COLS] = scaler.transform(test[SCALE_COLS])

    params = {
        "medians": medians,
        "clip_bounds": bounds,
        "scaler_mean": dict(zip(SCALE_COLS, scaler.mean_.tolist())),
        "scaler_scale": dict(zip(SCALE_COLS, scaler.scale_.tolist())),
        "columns": train.columns.tolist(),
    }
    return train, test, params


def preprocess(input_path: str, output_dir: str):
    """Full pipeline: raw CSV -> train.csv / test.csv ready for training."""
    df = clean(load_data(input_path))
    train, test = temporal_split(df)
    train, test, params = fit_transform(train, test)

    os.makedirs(output_dir, exist_ok=True)
    train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    with open(os.path.join(output_dir, "preprocess_params.json"), "w") as f:
        json.dump(params, f, indent=2)
    return train, test


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="BAF fraud preprocessing")
    parser.add_argument("--input", default=os.path.join(here, "..", "baf_raw", "baf_sample.csv"))
    parser.add_argument("--output", default=os.path.join(here, "baf_preprocessing"))
    args = parser.parse_args()

    train, test = preprocess(args.input, args.output)
    print(f"train={train.shape} fraud={train[TARGET].mean():.4f}")
    print(f"test={test.shape} fraud={test[TARGET].mean():.4f}")
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
