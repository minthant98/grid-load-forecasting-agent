from agent.state import ForecastAgentState
from agent.groq_client import call_groq


def generate_procurement_flag(state: ForecastAgentState) -> ForecastAgentState:
    """
    Generate a procurement risk flag.
    Only runs when classification == LOW_CONFIDENCE.
    """
    if state.get('error'):
        return state

    try:
        forecast_data    = state['forecast_data']
        peak_forecast    = state['peak_forecast']
        forecast_id      = state['forecast_id']

        predicted_values = [row['predicted_mw'] for row in forecast_data]
        lower_values     = [row['lower_bound']   for row in forecast_data]
        upper_values     = [row['upper_bound']   for row in forecast_data]

        max_interval = max(u - l for u, l in zip(upper_values, lower_values))
        mean_interval = sum(u - l for u, l in zip(upper_values, lower_values)) / len(forecast_data)

        prompt = f"""You are a grid operations analyst. The demand forecast has wide confidence intervals indicating high uncertainty.

Forecast details:
- Peak demand: {peak_forecast:,.0f} MW
- Maximum interval width: {max_interval:,.0f} MW
- Mean interval width: {mean_interval:,.0f} MW
- Classification: LOW_CONFIDENCE

Generate a procurement risk flag in this exact JSON format:
{{
    "risk_level": "HIGH" | "MEDIUM",
    "uncertain_range_mw": {{"low": <float>, "high": <float>}},
    "recommended_buffer_mw": <float>,
    "recommended_actions": ["action1", "action2"],
    "reasoning": "2-3 sentence explanation"
}}

Return only the JSON object, no other text."""

        response_text = call_groq(prompt, temperature=0.1)

        import json
        try:
            procurement_flag = json.loads(response_text)
        except json.JSONDecodeError:
            procurement_flag = {"raw_response": response_text}

        decision_entry = {
            'node':           'procurement_flag',
            'forecast_id':    forecast_id,
            'classification': state['classification'],
            'output':         procurement_flag,
        }

        return {
            **state,
            'procurement_flag': procurement_flag,
            'decisions':        state.get('decisions', []) + [decision_entry],
        }

    except Exception as e:
        return {
            **state,
            'error': f"generate_procurement_flag failed: {str(e)}"
        }