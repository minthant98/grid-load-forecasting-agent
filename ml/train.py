import joblib
import os
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

from ml.features import load_raw_data, build_features, FEATURES, TARGET
from ml.split import split_data
from ml.evaluate import compute_metrics


MODEL_PATH = 'models/xgb_final.joblib'


def train_model(data_path: str = 'data/pjme_clean.csv') -> dict:
    """
    Full training pipeline.
    Loads data, builds features, splits, trains XGBoost, evaluates on val set.
    Returns metrics dict.
    """
    print("Loading data...")
    df = load_raw_data(data_path)
    df = build_features(df)

    print("Splitting data...")
    train, val, test = split_data(df)

    X_train = train[FEATURES]
    y_train = train[TARGET]
    X_val   = val[FEATURES]
    y_val   = val[TARGET]

    print("Training XGBoost...")
    model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=50,
        eval_metric='mae',
        random_state=42
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100
    )

    print("Evaluating...")
    y_pred = model.predict(X_val)
    metrics = compute_metrics(y_val, y_pred, 'XGBoost Tuned')

    print(f"Saving model to {MODEL_PATH}...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return metrics


if __name__ == '__main__':
    train_model()