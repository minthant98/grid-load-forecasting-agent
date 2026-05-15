from agent.graph import build_graph


INITIAL_STATE = {
    'forecast_id':       '',
    'forecast_horizon':  48,
    'forecast_data':     [],
    'peak_forecast':     0.0,
    'classification':    '',
    'demand_response':   None,
    'procurement_flag':  None,
    'alert_payload':     None,
    'daily_briefing':    None,
    'decisions':         [],
    'notification_sent': False,
    'error':             None,
}


def run_agent_once() -> dict:
    """Run the forecast agent once and return the result."""
    graph = build_graph()
    return graph.invoke(INITIAL_STATE.copy())