import pandas as pd
import numpy as np


def load_raw_data(path: str) -> pd.DataFrame:
    """Load and clean raw PJM CSV data."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = 'Datetime'
    df = df.sort_index()

    # Remove duplicate timestamps
    df = df[~df.index.duplicated(keep='first')]

    # Reindex to complete hourly sequence and interpolate gaps
    full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq='h')
    df = df.reindex(full_range)
    df['PJME_MW'] = df['PJME_MW'].interpolate(method='linear')

    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour, day, month and cyclical encoded calendar features."""
    df = df.copy()

    df['hour']       = df.index.hour
    df['dayofweek']  = df.index.dayofweek
    df['month']      = df.index.month
    df['quarter']    = df.index.quarter
    df['year']       = df.index.year
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)

    df['hour_sin']   = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']   = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin']  = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos']  = np.cos(2 * np.pi * df['month'] / 12)

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag features — same hour yesterday, last week."""
    df = df.copy()

    df['lag_1h']   = df['PJME_MW'].shift(1)
    df['lag_24h']  = df['PJME_MW'].shift(24)
    df['lag_168h'] = df['PJME_MW'].shift(168)

    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling mean, std and max features. Shift by 1 to avoid leakage."""
    df = df.copy()

    df['rolling_mean_24h']  = df['PJME_MW'].shift(1).rolling(window=24).mean()
    df['rolling_std_24h']   = df['PJME_MW'].shift(1).rolling(window=24).std()
    df['rolling_mean_168h'] = df['PJME_MW'].shift(1).rolling(window=168).mean()
    df['rolling_max_24h']   = df['PJME_MW'].shift(1).rolling(window=24).max()

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run full feature engineering pipeline. Drops NaN rows from lag warmup."""
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = df.dropna()
    return df


FEATURES = [
    'hour', 'dayofweek', 'month', 'quarter', 'year', 'is_weekend',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
    'lag_1h', 'lag_24h', 'lag_168h',
    'rolling_mean_24h', 'rolling_std_24h', 'rolling_mean_168h', 'rolling_max_24h'
]

TARGET = 'PJME_MW'