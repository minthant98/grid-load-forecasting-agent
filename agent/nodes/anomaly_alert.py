from agent.state import ForecastAgentState
from agent.groq_client import call_groq


def generate_anomaly_alert(state: ForecastAgentState) -> ForecastAgentState:
    """
    Generate a high priority anomaly alert.
    Only runs when classification == ANOMALY.
    """
    if state.get('error'):
        return state

    try:
        forecast_data    = state['forecast_data']
        peak_forecast    = state['peak_forecast']
        forecast_id      = state['forecast_id']

        predicted_values = [row['predicted_mw'] for row in forecast_data]
        min_demand       = min(predicted_values)
        mean_demand      = sum(predicted_values) / len(predicted_values)

        prompt = f"""You are a grid operations analyst. An anomaly has been detected in the demand forecast.

Forecast details:
- Peak demand: {peak_forecast:,.0f} MW
- Minimum demand: {min_demand:,.0f} MW  
- Average demand: {mean_demand:,.0f} MW
- Classification: ANOMALY — demand deviates significantly from historical patterns

Generate a high priority alert in this exact JSON format:
{{
    "severity": "HIGH",
    "summary": "one sentence description of the anomaly",
    "possible_causes": ["cause1", "cause2", "cause3"],
    "recommended_actions": ["action1", "action2", "action3"],
    "requires_immediate_attention": true,
    "reasoning": "2-3 sentence explanation"
}}

Return only the JSON object, no other text."""

        response_text = call_groq(prompt, temperature=0.1)

        import json
        try:
            alert_payload = json.loads(response_text)
        except json.JSONDecodeError:
            alert_payload = {"raw_response": response_text}

        decision_entry = {
            'node':           'anomaly_alert',
            'forecast_id':    forecast_id,
            'classification': state['classification'],
            'output':         alert_payload,
        }

        return {
            **state,
            'alert_payload': alert_payload,
            'decisions':     state.get('decisions', []) + [decision_entry],
        }

    except Exception as e:
        return {
            **state,
            'error': f"generate_anomaly_alert failed: {str(e)}"
        }