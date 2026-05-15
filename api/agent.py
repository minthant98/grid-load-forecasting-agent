from fastapi import APIRouter
from agent.runner import run_agent_once

router = APIRouter(prefix="/api/agent", tags=["agent"])

decision_log = []


@router.post("/run")
def run_agent():
    """Trigger a manual agent run."""
    result = run_agent_once()

    entry = {
        "forecast_id":    result["forecast_id"],
        "classification": result["classification"],
        "peak_forecast":  result["peak_forecast"],
        "decisions":      result["decisions"],
        "error":          result["error"],
    }
    decision_log.append(entry)
    return entry


@router.get("/decisions")
def get_decisions():
    """Return all agent decisions."""
    return {"decisions": decision_log}