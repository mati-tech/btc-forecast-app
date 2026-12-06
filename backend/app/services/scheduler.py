"""Background loop: keep data fresh, (re)train when needed, make a forecast every hour.

Runs inside the web process (one instance, one worker). On Render's free plan the service
sleeps when idle; the loop simply catches up when it wakes, and the API also computes
forecasts on demand, so nothing depends on the loop running every hour.
"""
import logging
import threading
import time

from ..config import settings
from ..ml import binance
from ..ml.features import HOUR_MS
from . import forecasting, market_data, notifications, training

log = logging.getLogger(__name__)
_stop = threading.Event()
STATE = {"last_cycle": None, "last_error": None}


def cycle():
    """One hourly run. Forecasts and the Telegram message come first; training never blocks them."""
    if not training.active_records() and not training.STATUS["running"]:
        training.STATUS["message"] = "First start: downloading about two years of market data from Binance"
    forecasting.ensure_fresh_data(blocking=True)
    if training.active_records():
        forecast_and_notify()
    if settings.auto_train and not training.STATUS["running"]:
        todo = training.horizons_needing_training()
        if todo:
            threading.Thread(target=_train_then_forecast, args=(todo,), daemon=True, name="training").start()


def forecast_and_notify():
    forecasting.compute_and_store()
    try:
        notifications.notify_new_forecasts()
    except Exception:
        log.exception("telegram notification failed")


def _train_then_forecast(horizons):
    """Background training; when it finishes, forecast with the new models right away."""
    try:
        training.train_models(horizons)
    except Exception:
        log.exception("training failed")
    try:
        if training.active_records():
            forecast_and_notify()
    except Exception:
        log.exception("forecast after training failed")


def _loop():
    _stop.wait(3)
    last_hour, retries = None, 0
    while not _stop.is_set():
        hour = int(time.time() * 1000) // HOUR_MS
        # run once at start, then ~30 s after every hour closes (and retry every 5 min after errors)
        if hour != last_hour:
            try:
                cycle()
                STATE.update(last_cycle=time.time(), last_error=None)
                latest = market_data.latest_candle_open_time()
                if latest is not None and latest < forecasting.last_closed_open_time() and retries < 20:
                    retries += 1           # Binance has not published the new candle yet: try again in a minute
                    _stop.wait(max(60.0, binance.cooldown_left(settings.spot_base) + 5))   # or after a rate-limit pause
                    continue
                last_hour, retries = hour, 0
            except Exception as e:
                STATE["last_error"] = str(e)
                log.exception("scheduler cycle failed")
                _stop.wait(300)
                continue
        next_hour_s = (hour + 1) * HOUR_MS / 1000 + 30
        _stop.wait(max(5.0, min(60.0, next_hour_s - time.time())))


def start():
    _stop.clear()
    t = threading.Thread(target=_loop, daemon=True, name="scheduler")
    t.start()
    return t


def stop():
    _stop.set()
