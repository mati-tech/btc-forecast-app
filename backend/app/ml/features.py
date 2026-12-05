"""Feature engineering, copied from the research notebook (btc_forecast_v4.ipynb).

Keep this file identical in behaviour to the notebook: models trained in Colab are
only compatible with the server if both compute exactly the same features.
All features are causal: the value at hour t uses only data available when candle t closed.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

HOUR_MS = 3_600_000


def to_full_grid(df, step_ms):
    df = df.drop_duplicates("open_time").sort_values("open_time").set_index("open_time")
    grid = np.arange(int(df.index[0]), int(df.index[-1]) + 1, step_ms, dtype=np.int64)
    df = df.reindex(grid)
    imputed = df["close"].isna()
    df["close"] = df["close"].ffill()
    for c in ("open", "high", "low"):
        df[c] = df[c].fillna(df["close"])
    for c in ("volume", "trades", "taker_buy_base"):
        df[c] = df[c].fillna(0.0)
    df["imputed"] = imputed.astype(int)
    return df.rename_axis("open_time").reset_index()


def build_frame(sources: dict) -> pd.DataFrame:
    frame = to_full_grid(sources["btc_1h"], HOUR_MS)
    if "eth_1h" in sources:
        eth = sources["eth_1h"].drop_duplicates("open_time").set_index("open_time")["close"].rename("eth_close")
        frame = frame.join(eth, on="open_time")
    if "fut_1h" in sources:
        fut = (sources["fut_1h"].drop_duplicates("open_time").set_index("open_time")
               [["close", "volume", "taker_buy_base"]].add_prefix("fut_"))
        frame = frame.join(fut, on="open_time")
    if "funding" in sources:
        f = sources["funding"].sort_values("funding_time").rename(columns={"funding_time": "t"})
        f["t"] = f["t"].astype("int64")
        close_t = pd.DataFrame({"t": (frame["open_time"] + HOUR_MS - 1).astype("int64")})
        frame["funding_rate"] = pd.merge_asof(close_t, f, on="t", direction="backward")["funding_rate"].to_numpy()
    if "btc_15m" in sources:
        q = sources["btc_15m"].sort_values("open_time")[["open_time", "open", "close"]].copy()
        q["hour"] = (q["open_time"] // HOUR_MS) * HOUR_MS
        q["r"] = np.log(q["close"] / q["open"])
        g = q.groupby("hour")["r"]
        intra = pd.DataFrame({"q_last_ret": g.last(), "q_vol": g.std(ddof=0), "q_count": g.count()})
        intra.loc[intra["q_count"] < 4, ["q_last_ret", "q_vol"]] = np.nan  # incomplete hour
        frame = frame.join(intra[["q_last_ret", "q_vol"]], on="open_time")
    return frame.reset_index(drop=True)

# %% [markdown]
# ### 1.3 Features
# All features are **causal**: the value at hour *t* uses only data available when candle *t* closed.
# The feature list adapts to the sources that downloaded successfully, and the saved model remembers it.

# %%
MIN_HISTORY = 4900  # candles needed before every feature is defined (200-day average = 4800 h)
TABULAR_LAGS = 5


def _rsi(close, n=14):
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + avg_gain / (avg_loss + 1e-12))


def _z(x, n):
    return (x - x.rolling(n).mean()) / (x.rolling(n).std() + 1e-9)


def _ema_trend(close, fast=12, slow=26):
    return (close.ewm(span=fast, adjust=False, min_periods=slow).mean()
            - close.ewm(span=slow, adjust=False, min_periods=slow).mean()) / close


def _on_timeframe(series, step, func):
    """Indicator on `step`-hour candles ending at every hour (each phase t, t-step, ... separately; causal)."""
    vals, out = series.to_numpy(np.float64), np.full(len(series), np.nan)
    for o in range(step):
        idx = np.arange(o, len(vals), step)
        if len(idx) > 2:
            out[idx] = func(pd.Series(vals[idx])).to_numpy()
    return pd.Series(out, index=series.index)


def _adx(high, low, close, n=14):
    """Wilder's ADX and the signed directional difference (+DI − −DI), both scaled to [−1, 1]."""
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    wilder = dict(alpha=1 / n, adjust=False, min_periods=n)
    atr = tr.ewm(**wilder).mean()
    pdi = 100 * plus_dm.ewm(**wilder).mean() / (atr + 1e-12)
    mdi = 100 * minus_dm.ewm(**wilder).mean() / (atr + 1e-12)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi + 1e-12)
    return dx.ewm(**wilder).mean() / 100, (pdi - mdi) / 100


def _adx_on_timeframe(h, l, c, step, n=14):
    """ADX on `step`-hour candles ending at every hour."""
    hh, ll = h.rolling(step).max().to_numpy(), l.rolling(step).min().to_numpy()
    cc = c.to_numpy(np.float64)
    adx, di = np.full(len(c), np.nan), np.full(len(c), np.nan)
    for o in range(step):
        idx = np.arange(o, len(cc), step)
        if len(idx) > n + 2:
            a, d = _adx(pd.Series(hh[idx]), pd.Series(ll[idx]), pd.Series(cc[idx]), n)
            adx[idx], di[idx] = a.to_numpy(), d.to_numpy()
    return pd.Series(adx, index=c.index), pd.Series(di, index=c.index)


def _efficiency_ratio(c, n):
    return (c - c.shift(n)).abs() / (c.diff().abs().rolling(n).sum() + 1e-12)


def _variance_ratio(lr, k, window):
    rk = lr.rolling(k).sum()
    return rk.rolling(window).var() / (k * lr.rolling(window).var() + 1e-18)


MTF_FEATURES = ["rsi_4h", "rsi_1d", "rsi_1w", "trend_4h", "trend_1d", "trend_1w", "dist_ma_50d",
                "dist_ma_200d", "range_pos_30d", "adx_1h", "adx_1d", "di_1d", "tf_agree"]
REGIME_FEATURES = ["er_24", "er_168", "vr_4_168", "vr_24_720", "vol_pct_30d", "range_width_168"]
V4_FEATURES = MTF_FEATURES + REGIME_FEATURES


def compute_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.reset_index(drop=True)
    o, h, l, c = (df[k].astype(float) for k in ("open", "high", "low", "close"))
    v = df["volume"].astype(float)
    t = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    f = {}

    # --- BTC spot: returns on several timeframes
    lr = np.log(c).diff()
    f["log_ret"] = lr                       # keep first: momentum baseline uses column 0
    for k in (4, 12, 24, 72, 168):
        f[f"ret_{k}h"] = np.log(c / c.shift(k))
    # --- volatility and candle shape
    f["vol_24"] = lr.rolling(24).std()
    f["vol_168"] = lr.rolling(168).std()
    f["vol_ratio"] = lr.rolling(6).std() / (f["vol_24"] + 1e-12)
    f["hl_range"] = np.log(h / l)
    f["oc_ret"] = np.log(c / o)
    rng = (h - l).replace(0, np.nan)
    f["upper_wick"] = ((h - np.maximum(o, c)) / rng).fillna(0.0)
    f["lower_wick"] = ((np.minimum(o, c) - l) / rng).fillna(0.0)
    # --- activity and order flow
    f["volume_z"] = _z(np.log1p(v), 168)
    f["trades_z"] = _z(np.log1p(df["trades"].astype(float)), 168)
    f["taker_buy_ratio"] = (df["taker_buy_base"] / v.replace(0, np.nan)).fillna(0.5) - 0.5
    # --- classic indicators
    f["rsi_14"] = (_rsi(c, 14) - 50) / 50
    ema12 = c.ewm(span=12, adjust=False, min_periods=26).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    f["macd"] = (ema12 - ema26) / c
    f["dist_ma_24"] = c / c.rolling(24).mean() - 1
    f["dist_ma_168"] = c / c.rolling(168).mean() - 1
    f["dist_ma_720"] = c / c.rolling(720).mean() - 1
    lo, hi = l.rolling(168).min(), h.rolling(168).max()
    f["range_pos_168"] = (c - lo) / (hi - lo + 1e-9)
    # --- calendar
    hour, dow = t.dt.hour.to_numpy(), t.dt.dayofweek.to_numpy()
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)

    # --- ETH: market-wide momentum and relative strength
    if "eth_close" in df:
        e = df["eth_close"].astype(float).ffill(limit=3)
        f["eth_ret"] = np.log(e).diff()
        f["eth_ret_24h"] = np.log(e / e.shift(24))
        f["ethbtc_24h"] = f["eth_ret_24h"] - f["ret_24h"]
    # --- futures: premium over spot and futures order flow
    if "fut_close" in df:
        fc = df["fut_close"].astype(float).ffill(limit=3)
        fv = df["fut_volume"].astype(float)
        basis = fc / c - 1
        f["basis"] = basis * 100
        f["basis_chg_24h"] = (basis - basis.shift(24)) * 100
        f["fut_taker_ratio"] = (df["fut_taker_buy_base"] / fv.replace(0, np.nan)).fillna(0.5) - 0.5
        f["fut_spot_vol"] = np.log1p(fv) - np.log1p(v)
    # --- funding: positive = longs pay shorts (crowded longs)
    if "funding_rate" in df:
        fr = df["funding_rate"].astype(float).ffill() * 1e4   # in basis points
        f["funding"] = fr
        f["funding_chg_24h"] = fr - fr.shift(24)
    # --- inside the last hour (from 15-minute candles)
    if "q_last_ret" in df:
        f["q_last_ret"] = df["q_last_ret"].astype(float)
        f["q_vol"] = df["q_vol"].astype(float)

    # --- v4: higher timeframes (4-hour, daily, weekly candles ending at every hour)
    for name, step in (("4h", 4), ("1d", 24), ("1w", 168)):
        f[f"rsi_{name}"] = (_on_timeframe(c, step, lambda s: _rsi(s, 14)) - 50) / 50
        f[f"trend_{name}"] = _on_timeframe(c, step, _ema_trend)
    f["dist_ma_50d"] = c / c.rolling(50 * 24).mean() - 1
    f["dist_ma_200d"] = c / c.rolling(200 * 24).mean() - 1
    lo30, hi30 = l.rolling(720).min(), h.rolling(720).max()
    f["range_pos_30d"] = (c - lo30) / (hi30 - lo30 + 1e-9)
    f["adx_1h"], _ = _adx(h, l, c, 14)
    f["adx_1d"], f["di_1d"] = _adx_on_timeframe(h, l, c, 24, 14)
    signals = pd.concat([np.sign(f["macd"]), np.sign(f["trend_4h"]), np.sign(f["trend_1d"]), np.sign(f["trend_1w"]),
                         np.sign(f["dist_ma_50d"]), np.sign(f["dist_ma_200d"])], axis=1)
    f["tf_agree"] = signals.mean(axis=1, skipna=False)   # +1 = every timeframe up, −1 = every timeframe down
    # --- v4: market regime measures
    f["er_24"] = _efficiency_ratio(c, 24)
    f["er_168"] = _efficiency_ratio(c, 168)
    f["vr_4_168"] = np.log(_variance_ratio(lr, 4, 168))
    f["vr_24_720"] = np.log(_variance_ratio(lr, 24, 720))
    f["vol_pct_30d"] = f["vol_24"].rolling(720).rank(pct=True)
    f["range_width_168"] = np.log(hi / lo)

    out = pd.DataFrame(f).replace([np.inf, -np.inf], np.nan)
    out.iloc[: MIN_HISTORY - 1] = np.nan  # warm-up period
    return out


def tabular_features(features: pd.DataFrame) -> pd.DataFrame:
    """Flat features for classical models: current features + lagged returns."""
    tab = features.copy()
    for lag in range(1, TABULAR_LAGS + 1):
        tab[f"log_ret_lag{lag}"] = features["log_ret"].shift(lag)
    return tab


def make_labels(frame, horizon):
    """y=1 if close[t+h] > close[t]. Returns (y, future log return); last h rows are NaN."""
    c = frame["close"].astype(float).reset_index(drop=True)
    fut = np.log(c.shift(-horizon) / c)
    y = (fut > 0).astype(float)
    y[fut.isna()] = np.nan
    return y, fut


@dataclass
class Dataset:
    frame: pd.DataFrame
    features: np.ndarray        # (n_rows, n_features) raw, unscaled
    tabular: np.ndarray         # (n_rows, n_tab)
    y: np.ndarray               # (n_rows,) labels, NaN where unknown
    future_ret: np.ndarray      # (n_rows,) future log return
    positions: np.ndarray       # row indices of valid samples, sorted by time
    feature_columns: list
    tab_columns: list
    sources: list
    horizon: int
    window: int
    er168: np.ndarray = None    # regime inputs, kept for every feature set
    ret168: np.ndarray = None
    feature_set: str = "v4"

    @property
    def times(self):
        return pd.to_datetime(self.frame["open_time"], unit="ms", utc=True)

    def col(self, name):
        return self.features[:, self.feature_columns.index(name)]


def build_dataset(frame, sources, horizon, window, feature_set="v4"):
    """feature_set="v3" drops the v4 features; the valid hours are identical for both sets."""
    frame = frame.sort_values("open_time").reset_index(drop=True)
    feats_all = compute_features(frame)
    feats = feats_all if feature_set == "v4" else feats_all.drop(columns=V4_FEATURES)
    tab = tabular_features(feats)
    tab_all = tabular_features(feats_all)
    y, fut = make_labels(frame, horizon)

    ok = feats_all.notna().all(axis=1)
    valid = ok & tab_all.notna().all(axis=1) & y.notna()
    valid &= ok.astype(int).rolling(window).sum() == window
    imp = frame["imputed"].astype(int)
    bad = imp.rolling(window, min_periods=1).max() > 0
    for k in range(1, horizon + 1):
        bad |= imp.shift(-k).fillna(0) > 0
    valid &= ~bad
    positions = np.flatnonzero(valid.to_numpy())

    return Dataset(frame=frame, features=feats.to_numpy(np.float64), tabular=tab.to_numpy(np.float64),
                   y=y.to_numpy(np.float64), future_ret=fut.to_numpy(np.float64), positions=positions,
                   feature_columns=list(feats.columns), tab_columns=list(tab.columns),
                   sources=list(sources), horizon=horizon, window=window,
                   er168=feats_all["er_168"].to_numpy(np.float64), ret168=feats_all["ret_168h"].to_numpy(np.float64),
                   feature_set=feature_set)
