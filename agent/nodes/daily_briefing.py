import os
import json
import requests
from agent.state import ForecastAgentState
from agent.groq_client import call_groq

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"



def generate_daily_briefing(state: ForecastAgentState) -> ForecastAgentState:
    """
    Generate a plain-English daily briefing for the operations team.
    Only runs when classification == NORMAL.
    """
    if state.get('error'):
        return state

    try:
        forecast_data  = state['forecast_data']
        peak_forecast  = state['peak_forecast']
        forecast_id    = state['forecast_id']

        # Summarise forecast for prompt
        predicted_values = [row['predicted_mw'] for row in forecast_data]
        min_demand  = min(predicted_values)
        mean_demand = sum(predicted_values) / len(predicted_values)
        peak_hour   = forecast_data[predicted_values.index(max(predicted_values))]['timestamp']

        prompt = f"""You are a grid operations analyst. Write a concise daily briefing for the operations team.

Forecast summary for the next {state['forecast_horizon']} hours:
- Peak demand: {peak_forecast:,.0f} MW at {peak_hour}
- Minimum demand: {min_demand:,.0f} MW
- Average demand: {mean_demand:,.0f} MW
- Classification: NORMAL — no anomalies or high demand alerts

Write a 3-4 sentence briefing that:
1. Summarises expected demand levels
2. Notes the peak hour and any significant patterns
3. Confirms normal operating conditions
4. Ends with a recommended operational stance

Be direct and professional. No bullet points."""

        briefing = call_groq(prompt)

        decision_entry = {
            'node':           'daily_briefing',
            'forecast_id':    forecast_id,
            'classification': state['classification'],
            'output':         briefing,
        }

        return {
            **state,
            'daily_briefing': briefing,
            'decisions':      state.get('decisions', []) + [decision_entry],
        }

    except Exception as e:
        return {
            **state,
            'error': f"generate_daily_briefing failed: {str(e)}"
        }