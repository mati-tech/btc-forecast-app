"""Model code without database or web server: features, training, prediction, Colab import."""
import json

import numpy as np
import pytest

from app.ml.features import build_dataset, compute_features
from app.ml.modeling import (Predictor, SklearnBaseline, TrainedModel, accuracy_stats, load_colab_model,
                             make_baselines, train_horizon)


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
    assert len(ds.feature_columns) == 37          # same 37 features as btc_forecast_v3.ipynb
    assert ds.feature_columns[0] == "log_ret"
    assert len(ds.positions) > 5000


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
