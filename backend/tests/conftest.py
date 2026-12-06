"""Test setup: small settings and a fake Binance API with a synthetic market (no network needed).

Set DATABASE_URL to run the API tests against PostgreSQL (CI does); default is a temporary SQLite file.
"""
import os
import tempfile
import time

import numpy as np
import pytest

_tmp = tempfile.mkdtemp(prefix="btc_test_")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_tmp}/test.db")
os.environ.update({
    "SCHEDULER_ENABLED": "false", "HISTORY_DAYS": "400", "TRAIN_WINDOW_DAYS": "300",
    "EVAL_FOLDS": "2", "TEST_HOURS": "720", "GBOOST_MAX_ITER": "40", "MIN_TRAIN_SAMPLES": "1500",
    "STATIC_DIR": f"{_tmp}/no_static", "USE_FUTURES": "true",   # tests cover the futures features too
})

import requests  # noqa: E402

HOUR, QUARTER = 3_600_000, 900_000


def make_market(days=420, seed=1):
    """Synthetic BTC/ETH/futures market where next-hour returns depend a little on order flow."""
    rng = np.random.default_rng(seed)
    now = int(time.time() * 1000)
    end = (now // HOUR) * HOUR                    # open time of the candle in progress
    n = days * 24
    t = end - n * HOUR + np.arange(n) * HOUR      # last element = candle in progress (filtered out)
    s = rng.standard_normal(n)
    ret = 0.006 * rng.standard_t(4, n) / np.sqrt(2)
    ret[1:] += 0.0008 * s[:-1]
    close = 30000 * np.exp(np.cumsum(ret))
    openp = np.concatenate([[30000.0], close[:-1]])
    vol = np.exp(rng.normal(6, 0.4, n))
    tbb = vol * (0.5 + 0.06 * np.tanh(s))
    sub = 0.003 * rng.standard_normal((n, 4))
    sub = sub - sub.mean(1, keepdims=True) + (np.log(close / openp) / 4)[:, None]
    q_close = openp[:, None] * np.exp(np.cumsum(sub, 1))
    q_open = np.concatenate([openp[:, None], q_close[:, :3]], 1)
    high = np.maximum(q_open, q_close).max(1) * 1.001
    low = np.minimum(q_open, q_close).min(1) * 0.999
    basis = 0.0005 + 0.0002 * np.sin(np.arange(n) / 200)
    eth = 2000 * np.exp(np.cumsum(0.8 * ret + 0.004 * rng.standard_normal(n)))

    def kl(times, o, h, l, c, v, tb, step):
        return dict(t=times, o=o, h=h, l=l, c=c, v=v, tb=tb, step=step, tr=(v * 3).astype(int))

    data = {
        ("BTCUSDT", "1h", "spot"): kl(t, openp, high, low, close, vol, tbb, HOUR),
        ("ETHUSDT", "1h", "spot"): kl(t, eth, eth * 1.002, eth * 0.998, eth, vol * 10, vol * 5, HOUR),
        ("BTCUSDT", "15m", "spot"): kl((t[:, None] + np.arange(4) * QUARTER).ravel(), q_open.ravel(),
                                       np.maximum(q_open, q_close).ravel() * 1.0005,
                                       np.minimum(q_open, q_close).ravel() * 0.9995, q_close.ravel(),
                                       np.repeat(vol / 4, 4), np.repeat(tbb / 4, 4), QUARTER),
        ("BTCUSDT", "1h", "fut"): kl(t, openp * (1 + basis), high * (1 + basis), low * (1 + basis),
                                     close * (1 + basis), vol * 4, tbb * 4, HOUR),
    }
    fund_t = np.arange(t[0], now, 8 * HOUR)
    fund_r = 0.0001 + 0.00005 * rng.standard_normal(len(fund_t))
    return {"klines": data, "fund_t": fund_t, "fund_r": fund_r, "now": now, "last_close": float(close[-2])}


class _Resp:
    def __init__(self, payload, code=200, headers=None):
        self.payload, self.status_code, self.headers = payload, code, headers or {}

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeBinance:
    def __init__(self, market, block_futures=False):
        self.m, self.block_futures, self.calls = market, block_futures, 0

    rate_limit = None   # set to an HTTP code (429/418) to simulate Binance limiting this server

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        params = params or {}
        if self.rate_limit:
            return _Resp({"code": -1003, "msg": "Too many requests"}, self.rate_limit, {"Retry-After": "90"})
        if "fapi" in url and self.block_futures:
            return _Resp({"msg": "restricted location"}, 451)
        if url.endswith("/ticker/price"):
            return _Resp({"symbol": "BTCUSDT", "price": f"{self.m['last_close'] * 1.001:.2f}"})
        if url.endswith("/fundingRate"):
            ft, fr = self.m["fund_t"], self.m["fund_r"]
            i = np.searchsorted(ft, params["startTime"])
            j = min(i + params.get("limit", 100), len(ft))
            return _Resp([{"symbol": "BTCUSDT", "fundingTime": int(ft[k]), "fundingRate": f"{fr[k]:.8f}"}
                          for k in range(i, j)])
        kind = "fut" if "fapi" in url else "spot"
        d = self.m["klines"][(params["symbol"], params["interval"], kind)]
        i = np.searchsorted(d["t"], params["startTime"])
        j = min(i + params.get("limit", 500), len(d["t"]))
        rows = [[int(d["t"][k]), f"{d['o'][k]:.2f}", f"{d['h'][k]:.2f}", f"{d['l'][k]:.2f}", f"{d['c'][k]:.2f}",
                 f"{d['v'][k]:.4f}", int(d["t"][k]) + d["step"] - 1, "0", int(d["tr"][k]), f"{d['tb'][k]:.4f}",
                 "0", "0"] for k in range(i, j)]
        return _Resp(rows)


@pytest.fixture(scope="session")
def market():
    return make_market()


@pytest.fixture(autouse=True)
def fake_binance(market, monkeypatch):
    fake = FakeBinance(market)
    monkeypatch.setattr(requests.Session, "get", lambda self, url, params=None, timeout=None: fake.get(url, params, timeout))
    from app.ml import binance
    monkeypatch.setattr(binance, "_pause", lambda s: None)
    return fake


@pytest.fixture(scope="session")
def frame_and_sources(market):
    """Hourly frame built from the fake API, without a database."""
    import requests as rq
    from app.ml import binance
    from app.ml.features import build_frame
    fake = FakeBinance(market)
    orig, orig_pause = rq.Session.get, binance._pause
    rq.Session.get = lambda self, url, params=None, timeout=None: fake.get(url, params, timeout)
    binance._pause = lambda s: None
    try:
        start = market["klines"][("BTCUSDT", "1h", "spot")]["t"][0]
        sources = {name: binance.fetch_source(spec, int(start)) for name, spec in binance.source_specs().items()}
    finally:
        rq.Session.get, binance._pause = orig, orig_pause
    return build_frame(sources), list(sources)
