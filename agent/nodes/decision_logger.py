from datetime import datetime
from agent.state import ForecastAgentState


def log_decision(state: ForecastAgentState) -> ForecastAgentState:
    """
    Always runs last before notification.
    Prints the full decision audit log.
    In production this writes to PostgreSQL.
    """
    if state.get('error'):
        print(f"[ERROR] Agent run failed: {state['error']}")
        return state

    print("\n" + "=" * 60)
    print(f"AGENT DECISION LOG")
    print(f"Forecast ID:    {state['forecast_id']}")
    print(f"Classification: {state['classification']}")
    print(f"Peak Forecast:  {state['peak_forecast']:,.0f} MW")
    print(f"Timestamp:      {datetime.utcnow().isoformat()}")
    print("=" * 60)

    for decision in state.get('decisions', []):
        print(f"\nNode: {decision['node']}")
        print(f"Output: {decision['output']}")

    print("=" * 60 + "\n")

    return state