from fastapi import APIRouter
from ml.forecast import generate_forecast
from ml.features import load_raw_data
import pandas as pd

router = APIRouter(prefix="/api/forecasts", tags=["forecasts"])


@router.get("/latest")
def get_latest_forecast():
    """Return the latest 48hr forecast."""
    df_raw     = load_raw_data('data/pjme_clean.csv')
    df_history = df_raw.tail(200)
    forecast   = generate_forecast(df_history, horizon_hours=48)

    return {
        "forecast": forecast.reset_index().rename(
            columns={"timestamp": "timestamp"}
        ).to_dict(orient="records")
    }