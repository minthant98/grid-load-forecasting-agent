from fastapi import Request
from fastapi.routing import APIRouter
from starlette.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader
from ml.forecast import generate_forecast
from ml.features import load_raw_data
from api.agent import decision_log
import json

# Build Jinja2 env manually with no cache
_env = Environment(
    loader=FileSystemLoader("ui/templates"),
    auto_reload=True,
)
_env.filters['tojson'] = lambda x: json.dumps(x)

templates = Jinja2Templates(env=_env)
router = APIRouter()


@router.get("/")
def dashboard(request: Request):
    df_raw     = load_raw_data('data/pjme_clean.csv')
    df_history = df_raw.tail(200)
    forecast   = generate_forecast(df_history, horizon_hours=48)

    forecast_records = [
        {
            'timestamp':    str(row.Index),
            'predicted_mw': float(row.predicted_mw),
            'lower_bound':  float(row.lower_bound),
            'upper_bound':  float(row.upper_bound),
        }
        for row in forecast.itertuples()
    ]

    forecast_json   = json.dumps(forecast_records)
    latest_decision = decision_log[-1] if decision_log else None

    return templates.TemplateResponse("dashboard.html", {
        "request":         request,
        "forecast_json":   forecast_json,
        "latest_decision": latest_decision,
    })


@router.get("/decisions")
def decisions_page(request: Request):
    return templates.TemplateResponse("decisions.html", {
        "request":   request,
        "decisions": list(reversed(decision_log)),
    })