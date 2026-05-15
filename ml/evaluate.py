import numpy as np
import pandas as pd
from typing import Any


def compute_metrics(y_true: pd.Series | np.ndarray, 
                    y_pred: np.ndarray, 
                    model_name: str) -> dict[str, Any]:
    """
    Compute MAE, RMSE, MAPE and sMAPE.
    Returns a dict suitable for storing to the database.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae   = np.mean(np.abs(y_true - y_pred))
    rmse  = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape  = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100

    metrics = {
        'model':  model_name,
        'mae':    round(mae, 2),
        'rmse':   round(rmse, 2),
        'mape':   round(mape, 4),
        'smape':  round(smape, 4),
    }

    print(f"\n{model_name}")
    print(f"  MAE:   {mae:,.0f} MW")
    print(f"  RMSE:  {rmse:,.0f} MW")
    print(f"  MAPE:  {mape:.2f}%")
    print(f"  sMAPE: {smape:.2f}%")

    return metrics