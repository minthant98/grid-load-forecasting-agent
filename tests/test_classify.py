import pytest
from agent.nodes.classify import classify_forecast


def make_state(predicted_values: list[float], peak: float) -> dict:
    """Helper to build a minimal state for classification testing."""
    return {
        'forecast_id':       'test-id',
        'forecast_horizon':  48,
        'forecast_data':     [
            {
                'timestamp':    f'2018-08-03 {i:02d}:00:00',
                'predicted_mw': v,
                'lower_bound':  v * 0.95,
                'upper_bound':  v * 1.05,
            }
            for i, v in enumerate(predicted_values)
        ],
        'peak_forecast':     peak,
        'classification':    '',
        'demand_response':   None,
        'procurement_flag':  None,
        'alert_payload':     None,
        'daily_briefing':    None,
        'decisions':         [],
        'notification_sent': False,
        'error':             None,
    }


def test_normal_classification():
    values = [35000.0] * 48
    state  = make_state(values, peak=35000.0)
    result = classify_forecast(state)
    assert result['classification'] == 'NORMAL'


def test_high_demand_classification():
    values = [160000.0] * 48
    state  = make_state(values, peak=160000.0)
    result = classify_forecast(state)
    assert result['classification'] == 'HIGH_DEMAND'


def test_anomaly_classification():
    # One value is extreme outlier — will trigger anomaly
    values = [35000.0] * 47 + [500000.0]
    state  = make_state(values, peak=500000.0)
    result = classify_forecast(state)
    assert result['classification'] == 'ANOMALY'


def test_anomaly_takes_priority_over_high_demand():
    # Even with high demand, anomaly should win
    values = [160000.0] * 47 + [999000.0]
    state  = make_state(values, peak=999000.0)
    result = classify_forecast(state)
    assert result['classification'] == 'ANOMALY'


def test_error_state_passes_through():
    values = [35000.0] * 48
    state  = make_state(values, peak=35000.0)
    state['error'] = 'something went wrong upstream'
    result = classify_forecast(state)
    # Should not overwrite error or classify
    assert result['error'] == 'something went wrong upstream'
    assert result['classification'] == ''