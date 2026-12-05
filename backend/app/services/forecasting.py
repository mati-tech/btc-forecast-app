"""Live forecasts for 1 hour, 4 hours, 1 day and 1 week, stored and scored in the database."""
import logging
import math
import threading
import time
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import select

from ..config import HORIZON_CODES, HORIZON_NAMES, settings
from ..db import Candle, Forecast, SessionLocal, insert_ignore
from ..ml import binance
from ..ml.features import HOUR_MS, compute_features
from ..ml.modeling import Predictor
from . import market_data, training

log = logging.getLogger(__name__)
_price_cache = {"at": 0.0, "price": None}
_forecast_lock = threading.Lock()


class NotReady(Exception):
    """No trained model yet (first start) - the API answers 503 with the training status."""


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def current_price():
    if time.time() - _price_cache["at"] > 20:
        _price_cache.update(at=time.time(), price=binance.fetch_price())
    return _price_cache["price"]


def last_closed_open_time(now_ms=None):
    """Open time of the most recent hourly candle that has closed."""
    now_ms = now_ms or int(time.time() * 1000)
    return (now_ms // HOUR_MS) * HOUR_MS - HOUR_MS


def ensure_fresh_data(blocking=False):
    """Sync from Binance if the newest stored candle is older than the last closed hour."""
    latest = market_data.latest_candle_open_time()
    if latest is None or latest < last_closed_open_time():
        try:
            market_data.sync_market_data(min_interval_s=30, blocking=blocking)
        except Exception as e:  # serve slightly old data rather than nothing
            log.warning("sync failed: %s", e)
    return market_data.latest_candle_open_time()


def _strength(edge):
    return "coin flip" if edge < 0.02 else "slight" if edge < 0.05 else "clear"


def _test_summary(metrics, name):
    m = (metrics or {}).get("models", {}).get(name)
    if not m:
        return None
    conf = m.get("confident") or {}
    dm = m.get("dm_vs_prior") or {}
    beats = bool(dm.get("p_value") is not None and dm.get("dm_stat") is not None
                 and dm["p_value"] < 0.05 and dm["dm_stat"] < 0)
    prior = metrics["models"].get("prior", {})
    return {"accuracy": m.get("accuracy"), "ci95": m.get("ci95"), "p_value": m.get("p_value_vs_coinflip"),
            "confident_accuracy": conf.get("accuracy"), "confident_ci95": conf.get("ci95"),
            "coverage": conf.get("coverage"), "n_test": metrics.get("n_test"),
            "independent_periods": metrics.get("n_effective"), "prior_accuracy": prior.get("accuracy"),
            "beats_prior": beats, "test_start": metrics.get("test_start"), "test_end": metrics.get("test_end"),
            "gated_accuracy": (m.get("gated") or {}).get("accuracy"), "gated_ci95": (m.get("gated") or {}).get("ci95"),
            "gated_coverage": (m.get("gated") or {}).get("coverage"),
            "by_regime": {r: {"share": b.get("share"), "accuracy": b.get("accuracy"),
                              "confident_accuracy": b.get("confident_accuracy"), "confident_n": b.get("confident_n")}
                          for r, b in (m.get("by_regime") or {}).items()}}


def market_regime(feats_row, models):
    """Current regime (majority over the horizon models' thresholds) and its measures."""
    labels = [Predictor(tm).regime(feats_row)[0] for _, tm in models.values()]
    labels = [x for x in labels if x]
    if not labels:
        return None
    er, adx = feats_row.get("er_168"), feats_row.get("adx_1d")
    ok = lambda v: v is not None and not (isinstance(v, float) and math.isnan(v))  # noqa: E731
    return {"label": max(set(labels), key=labels.count), "efficiency": float(er) if ok(er) else None,
            "adx": float(adx) * 100 if ok(adx) else None}


def timeframe_view(f):
    """Top-down picture: trend, change and RSI on 1h, 4h, 1d and 1w candles, plus agreement."""
    def val(k):
        v = f.get(k)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)

    rows = []
    for label, trend, rsi, ret in (("1 hour", "macd", "rsi_14", "log_ret"), ("4 hours", "trend_4h", "rsi_4h", "ret_4h"),
                                   ("1 day", "trend_1d", "rsi_1d", "ret_24h"), ("1 week", "trend_1w", "rsi_1w", "ret_168h")):
        tr, rs, rt = val(trend), val(rsi), val(ret)
        if tr is None or rs is None or rt is None:
            continue
        rows.append({"timeframe": label, "trend": "up" if tr > 0 else "down",
                     "change": math.expm1(rt), "rsi": rs * 50 + 50})
    agree = val("tf_agree")
    return {"timeframes": rows,
            "agreement": None if agree is None else {"score": agree, "up": int(round((agree + 1) / 2 * 6)), "total": 6},
            "levels": {"dist_ma_50d": val("dist_ma_50d"), "dist_ma_200d": val("dist_ma_200d"),
                       "range_pos_30d": val("range_pos_30d")}}


def compute_and_store(models=None):
    """Make (or reuse) forecasts for the latest closed candle. Returns (frame_live, rows by horizon)."""
    models = models if models is not None else training.load_active_models()
    if not models:
        raise NotReady("No trained model yet")
    hours = max(Predictor(tm).history_needed for _, tm in models.values()) + 5
    names = list(dict.fromkeys(s for _, tm in models.values() for s in tm.cfg["sources"]))
    frame, _ = market_data.load_frame(hours=hours, names=names)
    feats = compute_features(frame)
    last = frame.iloc[-1]
    base = int(last.open_time)

    with _forecast_lock, SessionLocal() as db:
        existing = {f.horizon: f for f in db.execute(
            select(Forecast).where(Forecast.base_open_time == base)).scalars()}
        new_rows, errors = [], {}
        for h, (rec, tm) in models.items():
            if h in existing and existing[h].model_id == rec.id:
                continue
            try:
                p_up, _ = Predictor(tm).predict(features=feats)
            except Exception as e:
                errors[h] = str(e)
                log.warning("forecast %sh failed: %s", h, e)
                continue
            min_edge = float(tm.cfg.get("min_edge") or 0.0)
            edge = abs(p_up - 0.5)
            _, gated = Predictor(tm).regime(feats.iloc[-1].to_dict())
            confident = (edge >= min_edge if min_edge > 0 else edge >= 0.05) and not gated
            if h in existing:  # model was replaced since: update the forecast
                f = existing[h]
                f.p_up, f.confident, f.model_id, f.model_name = p_up, confident, rec.id, rec.name
            else:
                new_rows.append({"horizon": h, "base_open_time": base, "base_close": float(last.close),
                                 "p_up": p_up, "confident": confident, "model_id": rec.id,
                                 "model_name": rec.name, "created_at": datetime.now(timezone.utc)})
        insert_ignore(db, Forecast, new_rows, ["horizon", "base_open_time"])
        db.commit()
        rows = {f.horizon: f for f in db.execute(
            select(Forecast).where(Forecast.base_open_time == base)).scalars()}
    score_outcomes()
    return frame, feats, rows, errors


def score_outcomes():
    """Fill in the outcome of past forecasts whose target hour has closed."""
    with SessionLocal() as db:
        pending = db.execute(select(Forecast).where(Forecast.outcome_close.is_(None))).scalars().all()
        if not pending:
            return 0
        targets = {f.base_open_time + f.horizon * HOUR_MS for f in pending}
        closes = dict(db.execute(select(Candle.open_time, Candle.close).where(
            Candle.source == "btc_1h", Candle.open_time.in_(list(targets)))).all())
        n = 0
        for f in pending:
            c = closes.get(f.base_open_time + f.horizon * HOUR_MS)
            if c is not None:
                f.outcome_close = float(c)
                f.correct = bool((f.p_up >= 0.5) == (c > f.base_close))
                n += 1
        db.commit()
        return n


def _indicators(f):
    def g(name):
        v = f.get(name)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)

    out = []

    def add(name, value, reading):
        out.append({"name": name, "value": value, "reading": reading})

    lr, r4, r24, r168 = g("log_ret"), g("ret_4h"), g("ret_24h"), g("ret_168h")
    if None not in (lr, r4, r24):
        add("Last hour / 4h / 24h change", f"{math.expm1(lr):+.2%} / {math.expm1(r4):+.2%} / {math.expm1(r24):+.2%}",
            "up day" if r24 > 0 else "down day")
    if r168 is not None:
        add("Last 7 days change", f"{math.expm1(r168):+.2%}", "weekly uptrend" if r168 > 0 else "weekly downtrend")
    rp = g("range_pos_168")
    if rp is not None:
        add("Position in 7-day range", f"{rp:.0%}", "near the top" if rp > 0.8 else "near the bottom" if rp < 0.2 else "middle")
    d30 = g("dist_ma_720")
    if d30 is not None:
        add("Distance from 30-day average", f"{d30:+.2%}", "above" if d30 > 0 else "below")
    v24, vr = g("vol_24"), g("vol_ratio")
    if v24 is not None and vr is not None:
        add("Volatility (24h, daily)", f"{v24 * math.sqrt(24):.2%}",
            "calmer than usual" if vr < 0.8 else "more active than usual" if vr > 1.2 else "normal")
    rsi = g("rsi_14")
    if rsi is not None:
        rsi = rsi * 50 + 50
        add("RSI (14h)", f"{rsi:.0f}", "overbought" if rsi > 70 else "oversold" if rsi < 30 else "neutral")
    tb = g("taker_buy_ratio")
    if tb is not None:
        add("Aggressive buyers (spot)", f"{tb + 0.5:.1%}",
            "buyers dominate" if tb > 0.02 else "sellers dominate" if tb < -0.02 else "balanced")
    vz = g("volume_z")
    if vz is not None:
        add("Volume vs last week", f"{vz:+.1f} σ", "high" if vz > 1 else "low" if vz < -1 else "normal")
    q = g("q_last_ret")
    if q is not None:
        add("Last 15 minutes", f"{math.expm1(q):+.2%}", "rising into the close" if q > 0 else "falling into the close")
    e24, eb = g("eth_ret_24h"), g("ethbtc_24h")
    if e24 is not None and eb is not None:
        add("ETH 24h change", f"{math.expm1(e24):+.2%}", "ETH stronger than BTC" if eb > 0 else "ETH weaker than BTC")
    b = g("basis")
    if b is not None:
        add("Futures premium (basis)", f"{b:+.3f}%", "futures above spot" if b > 0 else "futures below spot")
    fr = g("funding")
    if fr is not None:
        add("Funding rate", f"{fr:+.2f} bp / 8h", "longs crowded" if fr > 1.5 else "shorts paying" if fr < 0 else "normal")
    return out


def get_forecasts(horizons=None):
    """Full response for the dashboard: base candle, four forecasts, indicators."""
    ensure_fresh_data(blocking=False)
    models = training.load_active_models()
    if not models:
        raise NotReady("No trained model yet")
    frame, feats, rows, errors = compute_and_store(models)
    last = frame.iloc[-1]
    base = int(last.open_time)
    base_close_ms = base + HOUR_MS
    price = current_price()
    last_feats = feats.iloc[-1].to_dict()
    items = []
    for h in settings.horizons:
        if horizons and h not in horizons:
            continue
        code, label = HORIZON_CODES[h], HORIZON_NAMES[h]
        item = {"horizon": code, "hours": h, "label": label, "target_time": iso(base_close_ms + h * HOUR_MS)}
        if h not in models:
            items.append({**item, "status": "not_trained"})
            continue
        rec, tm = models[h]
        f = rows.get(h)
        if f is None:
            items.append({**item, "status": "error", "error": errors.get(h, "forecast unavailable")})
            continue
        p = float(f.p_up)
        min_edge = float(tm.cfg.get("min_edge") or 0.0) or 0.05   # same rule as compute_and_store
        regime, gated = Predictor(tm).regime(last_feats)
        items.append({**item, "status": "ok", "p_up": p, "p_down": 1 - p,
                      "direction": "UP" if p >= 0.5 else "DOWN", "strength": _strength(abs(p - 0.5)),
                      "confident": bool(f.confident) and not gated, "threshold": min_edge,
                      "regime": regime, "no_signal": bool(gated),
                      "blocked_regimes": tm.cfg.get("blocked_regimes", []),
                      "feature_set": tm.cfg.get("feature_set", "v3"),
                      "model": rec.name, "model_source": rec.source,
                      "trained_until": iso(rec.trained_until), "test": _test_summary(rec.metrics, rec.name)})
    stale_min = (time.time() * 1000 - base_close_ms) / 60000
    return {"symbol": settings.symbol, "base_time": iso(base), "base_close_time": iso(base_close_ms),
            "base_close": float(last.close), "price_now": price,
            "minutes_since_close": round(stale_min, 1), "data_is_stale": base < last_closed_open_time(),
            "generated_at": datetime.now(timezone.utc).isoformat(), "forecasts": items,
            "indicators": _indicators(last_feats),
            "regime": market_regime(last_feats, models), **timeframe_view(last_feats),
            "sync_errors": market_data.last_sync_errors()}


def get_prices(hours=168):
    hours = int(min(max(hours, 24), 24 * 60))
    with SessionLocal() as db:
        rows = db.execute(select(Candle.open_time, Candle.close).where(Candle.source == "btc_1h")
                          .order_by(Candle.open_time.desc()).limit(hours)).all()
    return [{"time": iso(t + HOUR_MS), "close": float(c)} for t, c in reversed(rows)]


def _forecast_dict(f):
    target = f.base_open_time + HOUR_MS + f.horizon * HOUR_MS
    return {"horizon": HORIZON_CODES.get(f.horizon, f"{f.horizon}h"), "hours": f.horizon,
            "base_close_time": iso(f.base_open_time + HOUR_MS), "target_time": iso(target),
            "base_close": f.base_close, "p_up": f.p_up, "direction": "UP" if f.p_up >= 0.5 else "DOWN",
            "confident": f.confident, "model": f.model_name, "outcome_close": f.outcome_close,
            "went_up": None if f.outcome_close is None else f.outcome_close > f.base_close,
            "correct": f.correct}


def get_history(horizon=None, limit=50):
    with SessionLocal() as db:
        q = select(Forecast).order_by(Forecast.base_open_time.desc(), Forecast.horizon)
        if horizon:
            q = q.where(Forecast.horizon == horizon)
        rows = db.execute(q.limit(min(max(limit, 1), 500))).scalars().all()
    return [_forecast_dict(f) for f in rows]


def get_track_record():
    with SessionLocal() as db:
        rows = db.execute(select(Forecast.horizon, Forecast.correct, Forecast.confident)
                          .where(Forecast.correct.is_not(None))).all()
    df = pd.DataFrame(rows, columns=["horizon", "correct", "confident"])
    out = []
    for h in settings.horizons:
        g = df[df.horizon == h] if len(df) else df
        c = g[g.confident] if len(g) else g
        out.append({"horizon": HORIZON_CODES[h], "hours": h, "label": HORIZON_NAMES[h], "scored": int(len(g)),
                    "accuracy": float(g.correct.mean()) if len(g) else None,
                    "confident_scored": int(len(c)),
                    "confident_accuracy": float(c.correct.mean()) if len(c) else None})
    return out


def get_models_info():
    out = []
    recs = training.active_records()
    for h in settings.horizons:
        rec = recs.get(h)
        if rec is None:
            out.append({"horizon": HORIZON_CODES[h], "hours": h, "label": HORIZON_NAMES[h], "trained": False})
            continue
        m = rec.metrics or {}
        models_cmp = {name: {"accuracy": v.get("accuracy"), "ci95": v.get("ci95"), "log_loss": v.get("log_loss"),
                             "auc": v.get("auc")} for name, v in (m.get("models") or {}).items()}
        out.append({"horizon": HORIZON_CODES[h], "hours": h, "label": HORIZON_NAMES[h], "trained": True,
                    "model": rec.name, "source": rec.source,
                    "created_at": rec.created_at.isoformat() if rec.created_at else None,
                    "trained_until": iso(rec.trained_until), "threshold": (rec.config or {}).get("min_edge"),
                    "features": len((rec.config or {}).get("feature_columns", [])),
                    "sources": (rec.config or {}).get("sources", []),
                    "feature_set": (rec.config or {}).get("feature_set", "v3"),
                    "blocked_regimes": (rec.config or {}).get("blocked_regimes", []),
                    "regime_thresholds": (rec.config or {}).get("regime_thresholds"),
                    "feature_comparison": m.get("feature_comparison"),
                    "test": _test_summary(m, rec.name), "comparison": models_cmp})
    return out
