"""Model code without database or web server: features, training, prediction, Colab import."""
import json

import numpy as np
import pytest

from app.ml.features import build_dataset, compute_features
from app.ml.modeling import (REGIMES, Predictor, SklearnBaseline, TrainedModel, accuracy_stats, load_colab_model,
                             make_baselines, regime_gate, regime_labels, regime_thresholds, train_horizon)


def test_frame_has_all_sources(frame_and_sources):
    frame, sources = frame_and_sources
    assert sources == ["btc_1h", "eth_1h", "btc_15m", "fut_1h", "funding"]
    for col in ("eth_close", "fut_close", "funding_rate", "q_last_ret", "imputed"):
        assert col in frame
    assert np.all(np.diff(frame.open_time) == 3_600_000)  # complete hourly grid


def test_features_are_causal(frame_and_sources):
    frame, _ = frame_and_sources
    feats = compute_features(frame).to_numpy()
    cut = len(frame) - 300
    mod = frame.copy()
    for c in ("open", "high", "low", "close", "eth_close", "fut_close"):
        mod.loc[cut:, c] *= 1.5
    for c in ("funding_rate", "q_last_ret", "volume"):
        mod.loc[cut:, c] = mod.loc[cut:, c] * -3 + 0.001
    assert np.allclose(feats[:cut], compute_features(mod).to_numpy()[:cut], equal_nan=True)


def test_feature_list_matches_notebook(frame_and_sources):
    frame, sources = frame_and_sources
    ds = build_dataset(frame, sources, 1, 48)
    ds3 = build_dataset(frame, sources, 1, 48, "v3")
    assert len(ds.feature_columns) == 56          # same 56 features as btc_forecast_v4.ipynb
    assert len(ds3.feature_columns) == 37         # v3 set for comparison
    assert ds.feature_columns[0] == "log_ret" and ds3.feature_columns[0] == "log_ret"
    assert np.array_equal(ds.positions, ds3.positions)   # both sets are tested on the same hours
    assert len(ds.positions) > 3500


def test_overlap_corrected_stats():
    one = accuracy_stats(600, 1000, h=1)
    week = accuracy_stats(600, 1000, h=168)
    assert one["accuracy"] == week["accuracy"] == 0.6
    assert week["ci95"] > 5 * one["ci95"]          # far fewer independent weeks than hours
    assert week["p_value_vs_coinflip"] > one["p_value_vs_coinflip"]


@pytest.mark.parametrize("horizon", [1, 168])
def test_train_and_predict(frame_and_sources, horizon):
    frame, sources = frame_and_sources
    tm = train_horizon(frame, sources, horizon)
    rep = tm.metrics
    assert rep["best_model"] in ("momentum", "logreg", "gboost", "ensemble")
    assert set(rep["models"]) == {"prior", "momentum", "logreg", "gboost", "ensemble"}
    assert rep["n_test"] == 2 * 720
    assert 0 <= tm.cfg["min_edge"] <= 0.10
    # v4: regimes, gate and the v3 comparison
    assert tm.cfg["feature_set"] in ("v3", "v4") and tm.cfg["version"] == 4
    assert len(tm.cfg["regime_thresholds"]) == 2 and set(tm.cfg["blocked_regimes"]) <= set(REGIMES)
    best = rep["models"][rep["best_model"]]
    assert set(best["by_regime"]) == set(REGIMES)
    assert abs(sum(rep["regime_share"].values()) - 1) < 1e-9
    assert 0 <= best["gated"]["coverage"] <= best["confident"]["coverage"]
    assert set(rep["feature_comparison"]) == {"momentum", "logreg", "gboost", "ensemble"}
    assert "_oos" not in rep
    if horizon == 1:  # the synthetic market has a real 1-hour signal
        assert rep["models"]["logreg"]["accuracy"] > 0.52

    p, parts = Predictor(tm).predict(frame)
    assert 0.0 < p < 1.0 and len(parts) == len(tm.members)

    copy = TrainedModel.from_bytes(tm.to_bytes(), tm.horizon, tm.name)
    assert Predictor(copy).predict(frame)[0] == pytest.approx(p)
    json.dumps(rep, allow_nan=True)   # report must be JSON-serialisable


def test_import_colab_model(frame_and_sources, tmp_path):
    """Pickles from the notebook reference __main__.SklearnBaseline; the server must still load them."""
    import __main__
    import joblib

    frame, sources = frame_and_sources
    ds = build_dataset(frame, sources, 4, 48)
    pos = ds.positions[-3000:]
    model = next(b for b in make_baselines() if b.name == "logreg")
    model.fit(ds.tabular[pos], ds.y[pos])

    hdir = tmp_path / "model_v3" / "h4"
    hdir.mkdir(parents=True)
    old_module = SklearnBaseline.__module__
    SklearnBaseline.__module__ = "__main__"
    __main__.SklearnBaseline = SklearnBaseline
    try:
        joblib.dump(model, hdir / "logreg.joblib")
    finally:
        SklearnBaseline.__module__ = old_module
        del __main__.SklearnBaseline
    cfg = {"version": 3, "name": "logreg", "members": [{"kind": "sklearn", "name": "logreg", "file": "logreg.joblib"}],
           "feature_columns": ds.feature_columns, "tab_columns": ds.tab_columns, "scaler": None,
           "sources": sources, "window": 48, "horizon": 4, "min_edge": 0.03,
           "trained_from": 0, "trained_until": int(frame.open_time.iloc[-10]), "created_utc": "2026-01-01T00:00:00"}
    (hdir / "model_config.json").write_text(json.dumps(cfg))

    tm = load_colab_model(hdir)
    assert tm.source == "colab" and tm.horizon == 4
    p, _ = Predictor(tm).predict(frame)
    assert 0 < p < 1
    assert "__main__" not in str(tm.to_bytes()[:2000])   # re-pickled under the server's module


def test_colab_torch_model_rejected(tmp_path):
    hdir = tmp_path / "h1"
    hdir.mkdir()
    (hdir / "model_config.json").write_text(json.dumps(
        {"name": "hybrid", "horizon": 1, "members": [{"kind": "torch", "name": "hybrid", "seeds": []}]}))
    with pytest.raises(ValueError, match="PyTorch"):
        load_colab_model(hdir)


def test_regime_labels_and_gate():
    er = np.array([0.01, 0.05, 0.2, 0.3, 0.1])
    r168 = np.array([0.1, -0.1, 0.05, -0.05, 0.0])
    th = regime_thresholds(np.linspace(0, 0.3, 31))          # terciles 0.1 and 0.2
    assert list(regime_labels(er, r168, th)) == ["range", "range", "trend up", "trend down", "range"]
    # confident calls in "range" right only 40% of the time -> blocked; "trend up" 70% -> kept
    n = 50
    reg = np.array(["range"] * n + ["trend up"] * n, dtype=object)
    y = np.ones(2 * n)
    p = np.concatenate([np.where(np.arange(n) < 20, 0.7, 0.3), np.where(np.arange(n) < 35, 0.7, 0.3)])
    assert regime_gate(y, p, np.ones(2 * n, bool), reg) == ["range"]


def test_regime_of_latest_hour(frame_and_sources):
    frame, sources = frame_and_sources
    tm = train_horizon(frame, sources, 4)
    feats = compute_features(frame).iloc[-1].to_dict()
    label, gated = Predictor(tm).regime(feats)
    assert label in REGIMES and gated == (label in tm.cfg["blocked_regimes"])
    old = TrainedModel(horizon=4, name="x", members=tm.members, cfg={k: v for k, v in tm.cfg.items()
                                                                      if k not in ("regime_thresholds",)})
    assert Predictor(old).regime(feats) == (None, False)    # models from before v4 have no regimes


def test_server_without_futures(frame_and_sources):
    """Render's default: no futures data. Models train and forecast from spot data only."""
    frame, sources = frame_and_sources
    spot = frame.drop(columns=["fut_close", "fut_volume", "fut_taker_buy_base", "funding_rate"])
    spot_sources = [s for s in sources if s not in ("fut_1h", "funding")]
    tm = train_horizon(spot, spot_sources, 24)
    assert not any(c.startswith(("basis", "fut_", "funding")) for c in tm.cfg["feature_columns"])
    assert tm.cfg["sources"] == spot_sources
    p, _ = Predictor(tm).predict(spot)
    assert 0 < p < 1


def test_rate_limit_pauses_all_requests(fake_binance, monkeypatch):
    """After HTTP 429/418 the server sends nothing to Binance until the requested wait is over."""
    from app.ml import binance
    monkeypatch.setattr(binance, "_cooldown", {})
    fake_binance.rate_limit = 429
    with pytest.raises(binance.BinanceError, match="Rate limited"):
        binance.fetch_klines(binance.settings.spot_base, "/api/v3/klines", "BTCUSDT", "1h", 0)
    calls = fake_binance.calls
    assert calls == 1                                         # no retry while limited
    assert 115 < binance.cooldown_left(binance.settings.spot_base) <= 120   # max(Retry-After 90, 120)
    fake_binance.rate_limit = None
    with pytest.raises(binance.BinanceError, match="pausing"):
        binance.fetch_klines(binance.settings.spot_base, "/api/v3/klines", "BTCUSDT", "1h", 0)
    assert fake_binance.calls == calls                        # nothing sent during the pause
    assert binance.fetch_price() is None                      # live price also waits
