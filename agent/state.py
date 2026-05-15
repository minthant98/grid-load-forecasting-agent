from typing import TypedDict, Any


class ForecastAgentState(TypedDict):
    forecast_id:       str               # UUID of the forecast run
    forecast_horizon:  int               # hours ahead (24 or 48)
    forecast_data:     list[dict]        # list of {timestamp, predicted_mw, lower_bound, upper_bound}
    peak_forecast:     float             # highest predicted_mw in the horizon
    classification:    str               # NORMAL | HIGH_DEMAND | ANOMALY | LOW_CONFIDENCE
    demand_response:   dict | None       # DR schedule if triggered
    procurement_flag:  dict | None       # risk flag if triggered
    alert_payload:     dict | None       # alert content if triggered
    daily_briefing:    str | None        # generated briefing text
    decisions:         list[dict]        # audit log of every node decision
    notification_sent: bool              # whether notification was dispatched
    error:             str | None        # captures node-level failures