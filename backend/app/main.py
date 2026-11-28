"""FastAPI application: JSON API under /api and the Flutter web app at /."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from . import db
from .config import CODE_TO_HOURS, HORIZON_CODES, settings
from .services import forecasting, market_data, notifications, scheduler, training

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    if settings.scheduler_enabled:
        scheduler.start()
        notifications.start()
    yield
    scheduler.stop()
    notifications.stop()


app = FastAPI(title="BTC Forecast API", version="1.0.0", lifespan=lifespan,
              description="Probability that BTC is higher or lower after 1 hour, 4 hours, 1 day and 1 week.")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def _horizon(code: str) -> int:
    h = CODE_TO_HOURS.get(code.lower())
    if h is None:
        raise HTTPException(404, f"Unknown horizon '{code}'. Use one of: {', '.join(HORIZON_CODES.values())}")
    return h


def _not_ready():
    return HTTPException(503, detail={
        "status": "training" if training.STATUS["running"] else "not_ready",
        "message": training.STATUS["message"] or "The model has not been trained yet.",
        "log": training.STATUS["log"][-8:], "error": training.STATUS["error"]})


@app.api_route("/api/health", methods=["GET", "HEAD"])   # HEAD: uptime monitors such as UptimeRobot
def health():
    try:
        with db.SessionLocal() as s:
            s.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    recs = training.active_records() if db_ok else {}
    return {"status": "ok" if db_ok else "db_error", "database": db.engine.dialect.name,
            "models": {HORIZON_CODES[h]: r.name for h, r in sorted(recs.items())},
            "training": {k: training.STATUS[k] for k in ("running", "message", "error", "started_at", "finished_at")},
            "latest_candle": forecasting.iso(market_data.latest_candle_open_time())
            if db_ok and market_data.latest_candle_open_time() else None,
            "scheduler": scheduler.STATE,
            "telegram": {"enabled": notifications.STATE["enabled"], "bot": notifications.STATE["bot_username"],
                         "chats": len(notifications.recipients()) if db_ok and notifications.enabled() else 0,
                         "last_sent": notifications.STATE["last_sent"],
                         "last_error": notifications.STATE["last_error"]}}


@app.get("/api/forecast")
def forecast_all():
    """The four forecasts (1h, 4h, 1d, 1w) from the latest closed hourly candle."""
    try:
        return forecasting.get_forecasts()
    except forecasting.NotReady:
        raise _not_ready()
    except Exception as e:  # e.g. Binance unreachable and no data stored yet
        log.exception("forecast failed")
        raise HTTPException(503, detail={"status": "error", "message": str(e)})


@app.get("/api/forecast/{horizon}")
def forecast_one(horizon: str):
    """One horizon: 1h, 4h, 1d or 1w."""
    h = _horizon(horizon)
    try:
        data = forecasting.get_forecasts(horizons=[h])
    except forecasting.NotReady:
        raise _not_ready()
    except Exception as e:
        log.exception("forecast failed")
        raise HTTPException(503, detail={"status": "error", "message": str(e)})
    data["forecast"] = data["forecasts"][0]
    return data


@app.get("/api/prices")
def prices(hours: int = Query(168, ge=24, le=1440)):
    return forecasting.get_prices(hours)


@app.get("/api/history")
def history(horizon: str | None = None, limit: int = Query(50, ge=1, le=500)):
    return forecasting.get_history(_horizon(horizon) if horizon else None, limit)


@app.get("/api/track-record")
def track_record():
    return forecasting.get_track_record()


@app.get("/api/models")
def models():
    return {"models": forecasting.get_models_info(), "training": training.STATUS}


@app.post("/api/admin/retrain")
def retrain(x_admin_token: str = Header(default="")):
    """Start retraining all horizons in the background. Requires the ADMIN_TOKEN env variable."""
    if not settings.admin_token or x_admin_token != settings.admin_token:
        raise HTTPException(403, "Set ADMIN_TOKEN on the server and send it in the X-Admin-Token header")
    started = training.train_in_background()
    return {"started": started, "status": training.STATUS}


# The Flutter web build (frontend/build/web) is served from the same server, so the app
# and the API share one URL and need no CORS setup.
if settings.static_dir.exists():
    app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="web")
else:
    @app.get("/")
    def root():
        return {"message": "BTC Forecast API. The web app is not built here; see /docs for the API."}
