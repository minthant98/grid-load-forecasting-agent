import pandas as pd
import numpy as np
import pytest
from ml.features import add_calendar_features, add_lag_features, build_features


def make_sample_df(hours: int = 200) -> pd.DataFrame:
    """Create a minimal sample DataFrame for testing."""
    index = pd.date_range(start='2017-01-01', periods=hours, freq='h')
    return pd.DataFrame({'PJME_MW': np.random.uniform(25000, 45000, hours)}, index=index)


def test_calendar_features_columns():
    df = make_sample_df()
    df = add_calendar_features(df)
    expected = ['hour', 'dayofweek', 'month', 'quarter', 'year',
                'is_weekend', 'hour_sin', 'hour_cos', 'month_sin', 'month_cos']
    for col in expected:
        assert col in df.columns, f"Missing column: {col}"


def test_cyclical_encoding_bounds():
    df = make_sample_df()
    df = add_calendar_features(df)
    assert df['hour_sin'].between(-1, 1).all()
    assert df['hour_cos'].between(-1, 1).all()
    assert df['month_sin'].between(-1, 1).all()
    assert df['month_cos'].between(-1, 1).all()


def test_lag_features_shift():
    df = make_sample_df(hours=200)
    original_first = df['PJME_MW'].iloc[0]
    df = add_lag_features(df)
    # lag_1h at row 1 should equal original row 0
    assert df['lag_1h'].iloc[1] == original_first


def test_build_features_no_nulls():
    df = make_sample_df(hours=300)
    df = build_features(df)
    assert df.isnull().sum().sum() == 0


def test_build_features_drops_warmup_rows():
    df = make_sample_df(hours=300)
    df_feat = build_features(df)
    # Should have dropped first 168 rows due to lag_168h warmup
    assert len(df_feat) < len(df)