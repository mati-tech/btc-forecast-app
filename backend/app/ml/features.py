"""Feature engineering, copied from the research notebook (btc_forecast_v3.ipynb).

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
MIN_HISTORY = 750   # candles needed before every feature is defined (30-day average)
TABULAR_LAGS = 5


def _rsi(close, n=14):
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + avg_gain / (avg_loss + 1e-12))


def _z(x, n):
    return (x - x.rolling(n).mean()) / (x.rolling(n).std() + 1e-9)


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

    @property
    def times(self):
        return pd.to_datetime(self.frame["open_time"], unit="ms", utc=True)

    def col(self, name):
        return self.features[:, self.feature_columns.index(name)]


def build_dataset(frame, sources, horizon, window):
    frame = frame.sort_values("open_time").reset_index(drop=True)
    feats = compute_features(frame)
    tab = tabular_features(feats)
    y, fut = make_labels(frame, horizon)

    ok = feats.notna().all(axis=1)
    valid = ok & tab.notna().all(axis=1) & y.notna()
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
                   sources=list(sources), horizon=horizon, window=window)
