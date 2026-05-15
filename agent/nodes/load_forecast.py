import uuid
import pandas as pd
from agent.state import ForecastAgentState
from ml.forecast import generate_forecast


def load_forecast(state: ForecastAgentState) -> ForecastAgentState:
    """
    Load the latest forecast from the ML pipeline.
    Populates forecast_id, forecast_horizon, forecast_data, peak_forecast.
    """
    try:
        # Load recent history for lag features
        df_raw = pd.read_csv('data/pjme_clean.csv', index_col=0, parse_dates=True)
        df_history = df_raw.tail(200)

        horizon = state.get('forecast_horizon', 48)

        # Generate forecast
        forecast_df = generate_forecast(df_history, horizon_hours=horizon)

        # Convert to list of dicts for state storage
        forecast_data = [
            {
                'timestamp':    str(row.Index),
                'predicted_mw': row.predicted_mw,
                'lower_bound':  row.lower_bound,
                'upper_bound':  row.upper_bound,
            }
            for row in forecast_df.itertuples()
        ]

        peak_forecast = forecast_df['predicted_mw'].max()

        return {
            **state,
            'forecast_id':    str(uuid.uuid4()),
            'forecast_data':  forecast_data,
            'peak_forecast':  float(peak_forecast),
            'error':          None,
        }

    except Exception as e:
        return {
            **state,
            'error': f"load_forecast failed: {str(e)}"
        }