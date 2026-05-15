from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from apscheduler.schedulers.background import BackgroundScheduler
from api.forecasts import router as forecasts_router
from api.agent import router as agent_router
from agent.graph import build_graph
from agent.runner import run_agent_once, INITIAL_STATE
from ui.app import router as ui_router

app = FastAPI(title="Grid Load Forecasting Agent")

# Routers
app.include_router(forecasts_router)
app.include_router(agent_router)
app.include_router(ui_router)

# Scheduler
scheduler = BackgroundScheduler()


def scheduled_agent_run():
    print("Scheduled agent run starting...")
    graph  = build_graph()
    result = graph.invoke(INITIAL_STATE.copy())
    print(f"Scheduled run complete. Classification: {result['classification']}")


@app.on_event("startup")
def startup():
    scheduler.add_job(scheduled_agent_run, 'interval', hours=6)
    scheduler.start()
    print("Scheduler started — agent runs every 6 hours")


@app.on_event("shutdown")
def shutdown():
    scheduler.shutdown()


def run_agent_once() -> dict:
    """Run the forecast agent once and return the result."""
    graph = build_graph()
    return graph.invoke({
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
    })


if __name__ == '__main__':
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)