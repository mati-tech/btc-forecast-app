"""Keeps the candle history in the database up to date and loads it back as a pandas frame."""
import logging
import threading
import time

import pandas as pd
import requests
from sqlalchemy import delete, func, select

from ..config import settings
from ..db import Candle, Funding, SessionLocal, insert_ignore, max_open_time
from ..ml import binance
from ..ml.features import HOUR_MS, build_frame

log = logging.getLogger(__name__)
_sync_lock = threading.Lock()
_last_sync = {"at": 0.0, "errors": {}}
CANDLE_COLS = ["open", "high", "low", "close", "volume", "trades", "taker_buy_base"]


def _history_start_ms():
    return int(time.time() * 1000) - settings.history_days * 24 * HOUR_MS


def sync_market_data(min_interval_s=60, force=False, blocking=True):
    """Download new candles for every source since the last stored one. Returns {source: rows added}.

    Optional sources that fail (e.g. futures blocked in your region) are skipped and reported.
    With blocking=False it returns None immediately if another sync is running.
    """
    if not _sync_lock.acquire(blocking=blocking):
        return None
    try:
        return _sync(min_interval_s, force)
    finally:
        _sync_lock.release()


def _store(name, df):
    if name == "funding":
        rows = [{"funding_time": int(t), "funding_rate": float(r)} for t, r in zip(df["funding_time"], df["funding_rate"])]
        with SessionLocal() as db:
            insert_ignore(db, Funding, rows, ["funding_time"])
            db.commit()
    else:
        recs = df[["open_time"] + CANDLE_COLS].to_dict("records")
        rows = [{"source": name, "open_time": int(r["open_time"]), **{c: float(r[c]) for c in CANDLE_COLS}}
                for r in recs]
        with SessionLocal() as db:
            insert_ignore(db, Candle, rows, ["source", "open_time"])
            db.commit()
    return len(rows)


_backfilled = set()   # sources whose older history was already requested in this process


def _sync(min_interval_s, force):
    if not force and time.time() - _last_sync["at"] < min_interval_s:
        return {}
    added, errors, s = {}, {}, requests.Session()
    start_ms = _history_start_ms()
    for name, spec in binance.source_specs().items():
        try:
            with SessionLocal() as db:
                if name == "funding":
                    first = db.execute(select(func.min(Funding.funding_time))).scalar()
                    last = db.execute(select(func.max(Funding.funding_time))).scalar()
                else:
                    first = db.execute(select(func.min(Candle.open_time)).where(Candle.source == name)).scalar()
                    last = max_open_time(db, name)
            n = 0
            # older history missing (e.g. HISTORY_DAYS was raised): fetch it once
            if first is not None and int(first) > start_ms + 2 * 24 * HOUR_MS and name not in _backfilled:
                _backfilled.add(name)
                if spec["kind"] == "funding":
                    old = binance.fetch_funding(start_ms, s)
                else:
                    old = binance.fetch_klines(spec["base"], spec["path"], spec["symbol"], spec["interval"],
                                               start_ms, spec["limit"], s, end_ms=int(first))
                n += _store(name, old)
            df = binance.fetch_source(spec, start_ms if last is None else int(last) + 1, s)
            n += _store(name, df)
            added[name] = n
        except Exception as e:
            errors[name] = str(e)
            log.warning("sync %s failed: %s", name, e)
            if spec.get("required"):
                _last_sync["errors"] = errors
                raise
    _last_sync.update(at=time.time(), errors=errors)
    _prune_old()
    return added


def _prune_old():
    """Keep the database small: drop candles older than the history window (+30 days)."""
    cutoff = _history_start_ms() - 30 * 24 * HOUR_MS
    with SessionLocal() as db:
        db.execute(delete(Candle).where(Candle.open_time < cutoff))
        db.execute(delete(Funding).where(Funding.funding_time < cutoff))
        db.commit()


def last_sync_errors():
    return dict(_last_sync["errors"])


def load_sources(hours=None, names=None):
    """Read candles from the database. hours=None loads everything (training)."""
    since = None if hours is None else int(time.time() * 1000) - (hours + 2) * HOUR_MS
    wanted = names or list(binance.source_specs())
    out = {}
    with SessionLocal() as db:
        for name in wanted:
            if name == "funding":
                q = select(Funding.funding_time, Funding.funding_rate)
                if since is not None:
                    q = q.where(Funding.funding_time >= since - 3 * 24 * HOUR_MS)
                df = pd.DataFrame(db.execute(q.order_by(Funding.funding_time)).all(),
                                  columns=["funding_time", "funding_rate"])
            else:
                q = select(Candle.open_time, *[getattr(Candle, c) for c in CANDLE_COLS]).where(Candle.source == name)
                if since is not None:
                    q = q.where(Candle.open_time >= since)
                df = pd.DataFrame(db.execute(q.order_by(Candle.open_time)).all(), columns=["open_time"] + CANDLE_COLS)
            if len(df):
                key = "funding_time" if name == "funding" else "open_time"
                df[key] = df[key].astype("int64")
                out[name] = df
    if "btc_1h" not in out:
        raise RuntimeError("No BTC candles in the database yet")
    return out


def load_frame(hours=None, names=None):
    sources = load_sources(hours, names)
    return build_frame(sources), list(sources)


def latest_candle_open_time():
    with SessionLocal() as db:
        return max_open_time(db, "btc_1h")
