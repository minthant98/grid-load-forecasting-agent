from agent.state import ForecastAgentState
from agent.groq_client import call_groq


def generate_demand_response(state: ForecastAgentState) -> ForecastAgentState:
    """
    Generate a demand response schedule.
    Only runs when classification == HIGH_DEMAND.
    """
    if state.get('error'):
        return state

    try:
        forecast_data    = state['forecast_data']
        peak_forecast    = state['peak_forecast']
        forecast_id      = state['forecast_id']

        predicted_values = [row['predicted_mw'] for row in forecast_data]
        peak_hour        = forecast_data[predicted_values.index(max(predicted_values))]['timestamp']

        prompt = f"""You are a grid operations analyst. A high demand event is forecast.

Forecast details:
- Peak demand: {peak_forecast:,.0f} MW at {peak_hour}
- Forecast horizon: {state['forecast_horizon']} hours
- Classification: HIGH_DEMAND

Generate a demand response recommendation in this exact JSON format:
{{
    "trigger_hour": "HH:00",
    "duration_hours": <integer>,
    "target_reduction_mw": <float>,
    "recommended_actions": ["action1", "action2", "action3"],
    "confidence": "HIGH" | "MEDIUM" | "LOW",
    "reasoning": "2-3 sentence explanation"
}}

Return only the JSON object, no other text."""

        response_text = call_groq(prompt, temperature=0.1)

        import json
        try:
            demand_response = json.loads(response_text)
        except json.JSONDecodeError:
            demand_response = {"raw_response": response_text}

        decision_entry = {
            'node':           'demand_response',
            'forecast_id':    forecast_id,
            'classification': state['classification'],
            'output':         demand_response,
        }

        return {
            **state,
            'demand_response': demand_response,
            'decisions':       state.get('decisions', []) + [decision_entry],
        }

    except Exception as e:
        return {
            **state,
            'error': f"generate_demand_response failed: {str(e)}"
        }