import numpy as np
from agent.state import ForecastAgentState

# Configurable thresholds
DEMAND_HIGH_THRESHOLD_MW    = 150000.0
ANOMALY_SIGMA_THRESHOLD     = 3.0
CONFIDENCE_WIDTH_THRESHOLD  = 0.15


def classify_forecast(state: ForecastAgentState) -> ForecastAgentState:
    """
    Classify the forecast using deterministic threshold rules.
    No LLM call — rule-based logic is faster, cheaper, and auditable.

    Priority order:
        1. ANOMALY         — predicted_mw deviates >3σ from recent history
        2. HIGH_DEMAND     — peak forecast exceeds threshold
        3. LOW_CONFIDENCE  — confidence intervals are wide
        4. NORMAL          — default
    """
    if state.get('error'):
        return state

    try:
        forecast_data = state['forecast_data']
        predicted_values = [row['predicted_mw'] for row in forecast_data]
        lower_values     = [row['lower_bound']   for row in forecast_data]
        upper_values     = [row['upper_bound']   for row in forecast_data]

        mean_pred = np.mean(predicted_values)
        std_pred  = np.std(predicted_values)
        peak      = state['peak_forecast']

        # Check 1 — Anomaly (highest priority)
        z_scores = np.abs((np.array(predicted_values) - mean_pred) / (std_pred + 1e-9))
        if z_scores.max() > ANOMALY_SIGMA_THRESHOLD:
            classification = 'ANOMALY'

        # Check 2 — High demand
        elif peak > DEMAND_HIGH_THRESHOLD_MW:
            classification = 'HIGH_DEMAND'

        # Check 3 — Low confidence
        else:
            interval_widths = [
                (u - l) / (p + 1e-9)
                for u, l, p in zip(upper_values, lower_values, predicted_values)
            ]
            mean_width = np.mean(interval_widths)
            if mean_width > CONFIDENCE_WIDTH_THRESHOLD:
                classification = 'LOW_CONFIDENCE'

            # Default
            else:
                classification = 'NORMAL'

        return {
            **state,
            'classification': classification,
        }

    except Exception as e:
        return {
            **state,
            'error': f"classify_forecast failed: {str(e)}"
        }