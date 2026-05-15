import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from ml.features import build_features, FEATURES, TARGET
from ml.train import MODEL_PATH


def load_model():
    """Load the trained XGBoost model from disk."""
    return joblib.load(MODEL_PATH)


def generate_forecast(df_history: pd.DataFrame, horizon_hours: int = 48) -> pd.DataFrame:
    """
    Generate a forecast for the next horizon_hours.
    
    df_history: DataFrame with PJME_MW column and DatetimeIndex.
                Must contain at least 168 hours of history for lag features.
    
    Returns DataFrame with columns:
        timestamp, predicted_mw, lower_bound, upper_bound
    """
    model = load_model()

    # We forecast one hour at a time, appending each prediction
    # so that lag features for future hours use predicted values
    df = df_history.copy()
    last_timestamp = df.index.max()
    predictions = []

    for i in range(1, horizon_hours + 1):
        next_timestamp = last_timestamp + timedelta(hours=i)

        # Build features on the current history
        df_feat = build_features(df)

        # Get the last row of features — this represents the next hour
        last_features = df_feat[FEATURES].iloc[-1].values.reshape(1, -1)

        # Predict
        predicted_mw = float(model.predict(last_features)[0])

        # Simple confidence interval — ±5% as a baseline
        # Prophet would give better intervals; this is XGBoost fallback
        margin = predicted_mw * 0.05
        lower  = predicted_mw - margin
        upper  = predicted_mw + margin

        predictions.append({
            'timestamp':    next_timestamp,
            'predicted_mw': round(predicted_mw, 2),
            'lower_bound':  round(lower, 2),
            'upper_bound':  round(upper, 2),
        })

        # Append the prediction to history so next iteration has correct lags
        new_row = pd.DataFrame({'PJME_MW': [predicted_mw]}, index=[next_timestamp])
        df = pd.concat([df, new_row])

    return pd.DataFrame(predictions).set_index('timestamp')


if __name__ == '__main__':
    # Quick test — load the last 200 hours of clean data and forecast 48hrs ahead
    df_raw = pd.read_csv('data/pjme_clean.csv', index_col=0, parse_dates=True)
    df_history = df_raw.tail(200)

    print("Generating 48hr forecast...")
    forecast = generate_forecast(df_history, horizon_hours=48)
    print(forecast.head(10))
    print(f"\nForecast shape: {forecast.shape}")