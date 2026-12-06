"""Public Binance market data (no API key). Same endpoints as the notebook.

Note: Binance blocks requests from US IP addresses. Deploy the server in Europe or Asia
(render.yaml uses Frankfurt).
"""
import logging
import time
from urllib.parse import urlparse

import pandas as pd
import requests

from ..config import settings

log = logging.getLogger(__name__)

HOUR_MS = 3_600_000
INTERVAL_MS = {"15m": 900_000, "1h": HOUR_MS}
KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                 "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
KEEP_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "trades", "taker_buy_base"]
FUNDING_COLUMNS = ["funding_time", "funding_rate"]


def _pause(seconds):
    """Wait between requests (tests replace this to run fast)."""
    time.sleep(seconds)


class BinanceError(RuntimeError):
    pass


_cooldown = {}   # host -> time until which we send nothing (after HTTP 418/429)


def cooldown_left(url_or_host):
    host = urlparse(url_or_host).netloc or url_or_host
    return max(0.0, _cooldown.get(host, 0.0) - time.time())


def _get_json(session, url, params, retries=4):
    """GET with retries for network errors. On a rate limit (429) or ban (418) stop at once and send
    nothing to that host until the wait Binance asks for is over: retrying while limited makes
    Binance extend the ban."""
    host = urlparse(url).netloc
    left = cooldown_left(host)
    if left > 0:
        raise BinanceError(f"Rate limited on {url}: pausing requests to {host} for {left:.0f} more s")
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code in (418, 429):
                headers = getattr(r, "headers", None) or {}
                try:
                    wait = int(float(headers.get("Retry-After", 0)))
                except (TypeError, ValueError):
                    wait = 0
                wait = max(wait, 120 if r.status_code == 429 else 600)
                _cooldown[host] = time.time() + wait
                log.warning("Binance rate limit (HTTP %s) on %s: pausing requests for %s s", r.status_code, host, wait)
                raise BinanceError(f"Rate limited on {url} (HTTP {r.status_code}); pausing for {wait} s")
            if r.status_code == 451:
                raise BinanceError(f"{url} refused this server's location (HTTP 451). "
                                   "Host the server outside the US.")
            r.raise_for_status()
            return r.json()
        except BinanceError:
            raise
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise BinanceError(f"{url}: {e}") from e
            _pause(2 * (attempt + 1))
    raise BinanceError(f"No answer from {url}")


def fetch_klines(base, path, symbol, interval, start_ms, limit=1000, session=None, end_ms=None):
    s = session or requests.Session()
    rows, cursor, step = [], int(start_ms), INTERVAL_MS[interval]
    while True:
        params = {"symbol": symbol, "interval": interval, "startTime": cursor, "limit": limit}
        batch = _get_json(s, f"{base}{path}", params)
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + step
        if len(batch) < limit or (end_ms is not None and cursor > end_ms):
            break
        _pause(0.1)
    if not rows:
        return pd.DataFrame(columns=KEEP_COLUMNS)
    df = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    for col in KEEP_COLUMNS + ["close_time"]:
        df[col] = pd.to_numeric(df[col])
    df = df[df["close_time"] < int(time.time() * 1000)]  # drop the candle that is still open
    df = df.drop_duplicates("open_time").sort_values("open_time")
    df["open_time"] = df["open_time"].astype("int64")
    return df[KEEP_COLUMNS].reset_index(drop=True)


def fetch_funding(start_ms, session=None):
    s = session or requests.Session()
    rows, cursor = [], int(start_ms)
    while True:
        params = {"symbol": settings.symbol, "startTime": cursor, "limit": 1000}
        batch = _get_json(s, f"{settings.futures_base}/fapi/v1/fundingRate", params)
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1]["fundingTime"]) + 1
        if len(batch) < 1000:
            break
        _pause(0.1)
    if not rows:
        return pd.DataFrame(columns=FUNDING_COLUMNS)
    df = pd.DataFrame(rows)
    df = pd.DataFrame({"funding_time": pd.to_numeric(df["fundingTime"]).astype("int64"),
                       "funding_rate": pd.to_numeric(df["fundingRate"])})
    return df.drop_duplicates("funding_time").sort_values("funding_time").reset_index(drop=True)


def source_specs():
    """All data sources enabled in the settings. btc_1h is required, the others are optional."""
    specs = {"btc_1h": dict(kind="klines", base=settings.spot_base, path="/api/v3/klines",
                            symbol=settings.symbol, interval="1h", limit=1000, required=True)}
    if settings.use_eth:
        specs["eth_1h"] = dict(kind="klines", base=settings.spot_base, path="/api/v3/klines",
                               symbol=settings.alt_symbol, interval="1h", limit=1000)
    if settings.use_15m:
        specs["btc_15m"] = dict(kind="klines", base=settings.spot_base, path="/api/v3/klines",
                                symbol=settings.symbol, interval="15m", limit=1000)
    if settings.use_futures:
        specs["fut_1h"] = dict(kind="klines", base=settings.futures_base, path="/fapi/v1/klines",
                               symbol=settings.symbol, interval="1h", limit=1500)
        specs["funding"] = dict(kind="funding")
    return specs


def fetch_source(spec, start_ms, session=None):
    if spec["kind"] == "funding":
        return fetch_funding(start_ms, session)
    return fetch_klines(spec["base"], spec["path"], spec["symbol"], spec["interval"], start_ms,
                        spec["limit"], session)


def fetch_price(session=None):
    s = session or requests.Session()
    try:
        data = _get_json(s, f"{settings.spot_base}/api/v3/ticker/price", {"symbol": settings.symbol}, retries=1)
        return float(data["price"])
    except Exception:  # the live price is optional
        return None
