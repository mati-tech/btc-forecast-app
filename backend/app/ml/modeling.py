"""Models, metrics, walk-forward evaluation and the predictor.

Ported from the research notebook (btc_forecast_v3.ipynb), classical models only
(prior, momentum, logistic regression, gradient boosting and their ensemble), so the server
runs on a small machine without PyTorch.
"""
import io
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import settings
from .features import HOUR_MS, MIN_HISTORY, build_dataset, compute_features, tabular_features

log = logging.getLogger(__name__)
WINDOW = 48                    # same sample mask as the notebook
ENSEMBLE_MEMBERS = ["logreg", "gboost"]

# --------------------------------------------------------------------------- models

class PriorBaseline:
    """Always predicts the (weighted) share of up hours in training. No information."""
    name = "prior"

    def fit(self, x, y, w=None):
        self.p = float(np.average(y, weights=w))
        return self

    def predict_proba(self, x):
        return np.full(len(x), self.p)


class MomentumBaseline:
    """P(up | last hour up) and P(up | last hour down)."""
    name = "momentum"

    def fit(self, x, y, w=None):
        w = np.ones(len(y)) if w is None else w
        up = x[:, 0] > 0
        self.p_up = float(np.average(y[up], weights=w[up])) if up.any() else 0.5
        self.p_down = float(np.average(y[~up], weights=w[~up])) if (~up).any() else 0.5
        return self

    def predict_proba(self, x):
        return np.where(x[:, 0] > 0, self.p_up, self.p_down)


class SklearnBaseline:
    def __init__(self, name, estimator):
        self.name, self.estimator = name, estimator

    def fit(self, x, y, w=None):
        kw = {}
        if w is not None:
            step = self.estimator.steps[-1][0] if isinstance(self.estimator, Pipeline) else None
            kw = {f"{step}__sample_weight" if step else "sample_weight": w}
        self.estimator.fit(np.nan_to_num(x), y.astype(int), **kw)
        return self

    def predict_proba(self, x):
        return self.estimator.predict_proba(np.nan_to_num(x))[:, 1]


def make_baselines(seed=42, gboost_iter=None):
    gboost_iter = gboost_iter or settings.gboost_max_iter
    return [
        PriorBaseline(),
        MomentumBaseline(),
        SklearnBaseline("logreg", make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))),
        SklearnBaseline("gboost", HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.04, max_iter=gboost_iter, l2_regularization=1.0,
            min_samples_leaf=200, early_stopping=False, random_state=seed)),
    ]



# --------------------------------------------------------------------------- metrics

EPS = 1e-7


def log_loss_per_sample(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def expected_calibration_error(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def calibration_curve(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return [{"bin": b, "mean_pred": float(p[idx == b].mean()), "observed": float(y[idx == b].mean()),
             "count": int((idx == b).sum())} for b in range(bins) if (idx == b).any()]


def accuracy_stats(correct, n, h=1):
    """Accuracy with 95% range and p-value. Forecasts made every hour for an h-hour period overlap,
    so only about n/h of them are independent; the range and p-value use that effective size."""
    acc = correct / n if n else float("nan")
    n_eff = max(n / max(h, 1), 1.0) if n else 0
    k_eff = int(round(acc * n_eff)) if n else 0
    return {"accuracy": acc, "n_effective": n_eff,
            "ci95": 1.96 * math.sqrt(acc * (1 - acc) / n_eff) if n else float("nan"),
            "p_value_vs_coinflip": float(stats.binomtest(k_eff, max(int(round(n_eff)), k_eff), 0.5, alternative="greater").pvalue) if n else float("nan")}


def classification_metrics(y, p, h=1):
    y = y.astype(int)
    pred = (p >= 0.5).astype(int)
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")
    return {"n": len(y), **accuracy_stats(int((pred == y).sum()), len(y), h),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "auc": auc,
            "log_loss": float(log_loss_per_sample(y, p).mean()), "brier": float(np.mean((p - y) ** 2)),
            "ece": expected_calibration_error(y, p)}


def choose_edge(y, p, grid=None, min_cov=None, min_n=100):
    grid = settings.edge_grid if grid is None else grid
    min_cov = settings.min_coverage if min_cov is None else min_cov
    best_e, best_acc = 0.0, -1.0
    for e in grid:
        m = np.abs(p - 0.5) >= e
        if m.mean() < min_cov or m.sum() < min_n:
            continue
        acc = float(((p[m] >= 0.5) == y[m]).mean())
        if acc > best_acc + 1e-9:
            best_e, best_acc = float(e), acc
    return best_e


def selective_metrics(y, p, act, h=1):
    n = int(act.sum())
    correct = int(((p[act] >= 0.5) == y[act]).sum()) if n else 0
    return {"coverage": float(act.mean()), "n": n, **accuracy_stats(correct, n, h)}


def coverage_table(y, p, grid=None, h=1):
    """Descriptive only (computed on test data): accuracy at each confidence level."""
    rows = []
    for e in (settings.edge_grid if grid is None else grid):
        m = np.abs(p - 0.5) >= e
        if m.sum() >= 30:
            rows.append({"min_edge": e, **selective_metrics(y, p, m, h)})
    return pd.DataFrame(rows)


def diebold_mariano(loss_a, loss_b, h=1):
    """DM test with Harvey-Leybourne-Newbold correction. Negative stat => A has lower loss."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n, mean = len(d), d.mean()
    var = np.var(d)
    for k in range(1, h):
        var += 2 * np.mean((d[k:] - mean) * (d[:-k] - mean))
    if var <= 0:
        return {"dm_stat": float("nan"), "p_value": float("nan"), "mean_loss_diff": float(mean)}
    dm = mean / math.sqrt(var / n) * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"dm_stat": float(dm), "p_value": float(2 * stats.t.sf(abs(dm), df=n - 1)), "mean_loss_diff": float(mean)}




# --------------------------------------------------------------------------- market regimes

REGIMES = ["trend up", "trend down", "range", "mixed"]


def regime_thresholds(er168):
    """Efficiency-ratio terciles of the training period (range below the first, trend above the second)."""
    er168 = er168[~np.isnan(er168)]
    return [float(np.quantile(er168, 1 / 3)), float(np.quantile(er168, 2 / 3))]


def regime_labels(er168, ret168, thresholds):
    lo, hi = thresholds
    lab = np.full(len(er168), "mixed", dtype=object)
    lab[er168 <= lo] = "range"
    lab[(er168 >= hi) & (ret168 > 0)] = "trend up"
    lab[(er168 >= hi) & (ret168 <= 0)] = "trend down"
    return lab


def regime_gate(y_cal, p_cal, act_cal, reg_cal):
    """Regimes where the model's confident validation calls were no better than a coin flip."""
    blocked = []
    for r in REGIMES:
        s = act_cal & (reg_cal == r)
        if s.sum() >= settings.gate_min_n and ((p_cal[s] >= 0.5) == y_cal[s]).mean() <= settings.gate_max_acc:
            blocked.append(r)
    return blocked


def _regime_stats(y, p, act, sel):
    n, nc = int(sel.sum()), int((sel & act).sum())
    return {"share": float(sel.mean()), "n": n,
            "accuracy": float(((p[sel] >= 0.5) == y[sel]).mean()) if n else None,
            "confident_n": nc,
            "confident_accuracy": float(((p[sel & act] >= 0.5) == y[sel & act]).mean()) if nc else None}


# --------------------------------------------------------------------------- walk-forward

def walk_forward_splits(n, n_folds, test_size, embargo, train_window=None, min_train=3000):
    first_test = n - n_folds * test_size
    if first_test - embargo < min_train:
        raise ValueError(f"Not enough data: {n} samples for {n_folds} folds x {test_size} "
                         f"(need at least {min_train + embargo + n_folds * test_size}).")
    for k in range(n_folds):
        start = first_test + k * test_size
        end_train = start - embargo
        begin = 0 if train_window is None else max(0, end_train - train_window)
        yield np.arange(begin, end_train), np.arange(start, start + test_size)


def split_train(train_idx, es_frac, cal_frac, embargo):
    n = len(train_idx)
    n_cal, n_es = max(int(n * cal_frac), 1), max(int(n * es_frac), 1)
    cal = train_idx[n - n_cal:]
    es = train_idx[n - n_cal - embargo - n_es: n - n_cal - embargo]
    fit = train_idx[: n - n_cal - 2 * embargo - n_es]
    return fit, es, cal


def recency_weights(ds, idx):
    if not settings.half_life_days or settings.half_life_days <= 0:
        return np.ones(len(idx))
    hours = ds.frame["open_time"].to_numpy()[ds.positions[idx]] / HOUR_MS
    w = 0.5 ** ((hours.max() - hours) / (settings.half_life_days * 24))
    return w / w.mean()


def _fit_members(ds, base_i, cal_i, test_i=None):
    """Fit all classical models on base_i. Returns ({name: P(up) on cal}, {name: P(up) on test}, {name: model})."""
    pos = ds.positions
    y = ds.y[pos[base_i]]
    w = recency_weights(ds, base_i)
    cal_p, test_p, fitted = {}, {}, {}
    for model in make_baselines():
        model.fit(ds.tabular[pos[base_i]], y, w)
        fitted[model.name] = model
        cal_p[model.name] = model.predict_proba(ds.tabular[pos[cal_i]])
        if test_i is not None:
            test_p[model.name] = model.predict_proba(ds.tabular[pos[test_i]])
    cal_p["ensemble"] = np.mean([cal_p[m] for m in ENSEMBLE_MEMBERS], axis=0)
    if test_i is not None:
        test_p["ensemble"] = np.mean([test_p[m] for m in ENSEMBLE_MEMBERS], axis=0)
    return cal_p, test_p, fitted


def evaluate_horizon(ds, folds, test_size, progress=None):
    """Walk-forward test of all models for one horizon. Returns a JSON-able report."""
    pos, n, h = ds.positions, len(ds.positions), ds.horizon
    names = ["prior", "momentum", "logreg", "gboost", "ensemble"]
    oos = {m: np.full(n, np.nan) for m in names}
    act = {m: np.zeros(n, dtype=bool) for m in names}
    act_g = {m: np.zeros(n, dtype=bool) for m in names}
    blocked = {m: [] for m in names}
    reg_oos = np.full(n, "", dtype=object)
    splits = list(walk_forward_splits(n, folds, test_size, h, settings.train_window_hours, settings.min_train))
    for k, (tr, te) in enumerate(splits):
        fit_i, es_i, cal_i = split_train(tr, settings.es_frac, settings.cal_frac, h)
        base_i = np.concatenate([fit_i, es_i])
        cal_p, test_p, _ = _fit_members(ds, base_i, cal_i, te)
        y_cal = ds.y[pos[cal_i]]
        th = regime_thresholds(ds.er168[pos[fit_i]])
        reg_cal = regime_labels(ds.er168[pos[cal_i]], ds.ret168[pos[cal_i]], th)
        reg_te = regime_labels(ds.er168[pos[te]], ds.ret168[pos[te]], th)
        reg_oos[te] = reg_te
        for m in names:
            edge = choose_edge(y_cal, cal_p[m])
            oos[m][te] = test_p[m]
            act[m][te] = np.abs(test_p[m] - 0.5) >= edge
            b = regime_gate(y_cal, cal_p[m], np.abs(cal_p[m] - 0.5) >= edge, reg_cal)
            blocked[m].append(b)
            act_g[m][te] = act[m][te] & ~np.isin(reg_te, b)
        if progress:
            progress(f"{h}h ({ds.feature_set} features): test fold {k + 1}/{len(splits)} done")

    idx = np.flatnonzero(~np.isnan(oos["prior"]))
    y = ds.y[pos[idx]]
    losses = {m: log_loss_per_sample(y, oos[m][idx]) for m in names}
    models = {}
    reg = reg_oos[idx]
    for m in names:
        p, a = oos[m][idx], act[m][idx]
        models[m] = {**classification_metrics(y, p, h), "confident": selective_metrics(y, p, a, h),
                     "gated": {**selective_metrics(y, p, act_g[m][idx], h), "blocked_per_fold": blocked[m]},
                     "by_regime": {r: _regime_stats(y, p, a, reg == r) for r in REGIMES}}
        if m != "prior":
            models[m]["dm_vs_prior"] = diebold_mariano(losses[m], losses["prior"], h)
    best = min((m for m in names if m != "prior"), key=lambda m: models[m]["log_loss"])
    times = ds.times
    return {"horizon": h, "feature_set": ds.feature_set, "n_features": len(ds.feature_columns),
            "regime_share": {r: float((reg == r).mean()) for r in REGIMES},
            "_oos": {m: oos[m][idx] for m in names}, "_y": y,
            "n_test": int(len(idx)), "n_effective": float(len(idx) / h),
            "test_up_rate": float(y.mean()), "folds": len(splits),
            "test_start": str(times.iloc[pos[idx[0]]]), "test_end": str(times.iloc[pos[idx[-1]]]),
            "models": models, "best_model": best}


@dataclass
class TrainedModel:
    horizon: int
    name: str
    members: list
    cfg: dict
    metrics: dict = field(default_factory=dict)
    source: str = "server"

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        joblib.dump({"members": self.members, "cfg": self.cfg}, buf, compress=3)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, blob: bytes, horizon: int, name: str, metrics=None, source="server"):
        data = joblib.load(io.BytesIO(blob))
        return cls(horizon=horizon, name=name, members=data["members"], cfg=data["cfg"],
                   metrics=metrics or {}, source=source)


def train_final(ds, model_name):
    """Train the chosen model on the most recent training window, as in the notebook's export_final."""
    pos, n, h = ds.positions, len(ds.positions), ds.horizon
    tw = settings.train_window_hours
    tr = np.arange(0 if tw is None else max(0, n - tw), n)
    fit_i, es_i, cal_i = split_train(tr, settings.es_frac, settings.cal_frac, h)
    base_i = np.concatenate([fit_i, es_i])
    cal_p, _, fitted = _fit_members(ds, base_i, cal_i)
    member_names = ENSEMBLE_MEMBERS if model_name == "ensemble" else [model_name]
    members = [fitted[m] for m in member_names]
    min_edge = choose_edge(ds.y[pos[cal_i]], cal_p[model_name])
    thresholds = regime_thresholds(ds.er168[pos[fit_i]])
    reg_cal = regime_labels(ds.er168[pos[cal_i]], ds.ret168[pos[cal_i]], thresholds)
    blocked = regime_gate(ds.y[pos[cal_i]], cal_p[model_name], np.abs(cal_p[model_name] - 0.5) >= min_edge, reg_cal)
    cfg = {"version": 4, "name": model_name, "members": [{"kind": "sklearn", "name": m} for m in member_names],
           "feature_set": ds.feature_set, "regime_thresholds": thresholds, "blocked_regimes": blocked,
           "feature_columns": ds.feature_columns, "tab_columns": ds.tab_columns, "scaler": None,
           "sources": ds.sources, "window": ds.window, "horizon": h, "min_edge": min_edge,
           "trained_from": int(ds.frame["open_time"].iloc[pos[tr[0]]]),
           "trained_until": int(ds.frame["open_time"].iloc[pos[-1]]),
           "n_train": int(len(base_i)),
           "created_utc": datetime.now(timezone.utc).isoformat()}
    return members, cfg


def compare_feature_sets(rep4, rep3, h):
    """Same models, same test hours: v4 vs v3 features (DM on log loss; negative = v4 better)."""
    y = rep4["_y"]
    out = {}
    for m in rep3["models"]:
        if m == "prior" or m not in rep4["models"]:
            continue
        a, b = rep4["models"][m], rep3["models"][m]
        dm = diebold_mariano(log_loss_per_sample(y, rep4["_oos"][m]), log_loss_per_sample(y, rep3["_oos"][m]), h)
        out[m] = {"v3_accuracy": b["accuracy"], "v4_accuracy": a["accuracy"], "v3_log_loss": b["log_loss"],
                  "v4_log_loss": a["log_loss"], "v3_gated_accuracy": b["gated"]["accuracy"],
                  "v4_gated_accuracy": a["gated"]["accuracy"], "dm_stat": dm["dm_stat"], "dm_p": dm["p_value"]}
    return out


def train_horizon(frame, sources, horizon, folds=None, test_size=None, progress=None) -> TrainedModel:
    """Walk-forward test with v4 features (and v3 for comparison), keep the best model by test log loss
    across both feature sets, then train it on the most recent data."""
    folds = folds or settings.eval_folds
    test_size = test_size or settings.test_hours
    datasets = {"v4": build_dataset(frame, sources, horizon, WINDOW, "v4")}
    reports = {"v4": evaluate_horizon(datasets["v4"], folds, test_size, progress)}
    if settings.compare_v3:
        datasets["v3"] = build_dataset(frame, sources, horizon, WINDOW, "v3")
        reports["v3"] = evaluate_horizon(datasets["v3"], folds, test_size, progress)
    fs, best = min(((s, m) for s, r in reports.items() for m in r["models"] if m != "prior"),
                   key=lambda sm: reports[sm[0]]["models"][sm[1]]["log_loss"])
    members, cfg = train_final(datasets[fs], best)
    report = dict(reports[fs])
    report["best_model"] = best
    if "v3" in reports:
        report["feature_comparison"] = compare_feature_sets(reports["v4"], reports["v3"], horizon)
    for r in reports.values():
        r.pop("_oos", None), r.pop("_y", None)
    report.pop("_oos", None), report.pop("_y", None)
    log.info("horizon %sh: best=%s (%s features) acc=%.4f blocked=%s", horizon, best, fs,
             report["models"][best]["accuracy"], cfg["blocked_regimes"])
    return TrainedModel(horizon=horizon, name=best, members=members, cfg=cfg, metrics=report)


# --------------------------------------------------------------------------- prediction

class Predictor:
    """P(up) for the last row of an hourly frame, from a TrainedModel."""

    def __init__(self, model: TrainedModel):
        self.model = model
        self.cfg = model.cfg

    @property
    def history_needed(self):
        return max(MIN_HISTORY + self.cfg.get("window", WINDOW), 600)

    def regime(self, features_row):
        """(regime of the latest hour with this model's thresholds, True if the model gives no signal there)."""
        th = self.cfg.get("regime_thresholds")
        er, r168 = features_row.get("er_168"), features_row.get("ret_168h")
        if not th or er is None or r168 is None or np.isnan(er) or np.isnan(r168):
            return None, False
        label = regime_labels(np.array([er]), np.array([r168]), th)[0]
        return label, label in self.cfg.get("blocked_regimes", [])

    def predict(self, frame=None, features=None):
        feats = compute_features(frame) if features is None else features
        missing = [c for c in self.cfg["feature_columns"] if c not in feats]
        if missing:
            raise ValueError(f"Live data lacks features {missing}: a data source is missing.")
        feats = feats[self.cfg["feature_columns"]]
        tab = tabular_features(feats)[self.cfg["tab_columns"]]
        row = tab.iloc[[-1]].to_numpy(np.float64)
        if np.isnan(row).any():
            bad = [c for c, v in zip(self.cfg["tab_columns"], row[0]) if np.isnan(v)]
            raise ValueError(f"Not enough history for features {bad[:5]} (or a source has a gap)")
        parts = {getattr(m, "name", f"m{i}"): float(m.predict_proba(row)[0]) for i, m in enumerate(self.model.members)}
        return float(np.mean(list(parts.values()))), parts


# --------------------------------------------------------------------------- Colab import

def _load_notebook_pickle(path):
    """The notebook pickles its classes as __main__.X; map them to this module while loading."""
    import __main__
    added = []
    for cls in (PriorBaseline, MomentumBaseline, SklearnBaseline):
        if not hasattr(__main__, cls.__name__):
            setattr(__main__, cls.__name__, cls)
            added.append(cls.__name__)
    try:
        return joblib.load(path)
    finally:
        for name in added:
            delattr(__main__, name)


def load_colab_model(model_dir, report_path=None) -> TrainedModel:
    """Load one horizon folder (model_v3/hX) saved by the notebook. Only sklearn models are supported."""
    from pathlib import Path
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "model_config.json").read_text())
    members = []
    for m in cfg["members"]:
        if m["kind"] != "sklearn":
            raise ValueError(f"Member '{m['name']}' is a PyTorch model; the server runs classical models only. "
                             "In the notebook set CHOSEN = {h: 'gboost'} (or logreg/ensemble without deep "
                             "models) and export again.")
        members.append(_load_notebook_pickle(model_dir / m["file"]))
    metrics = {}
    if report_path and Path(report_path).exists():
        rep = json.loads(Path(report_path).read_text())
        metrics = {"horizon": rep["horizon"], "n_test": rep["n_test"], "test_up_rate": rep["test_up_rate"],
                   "n_effective": rep["n_test"] / rep["horizon"], "models": rep["models"],
                   "best_model": rep.get("best_model_by_log_loss")}
    return TrainedModel(horizon=int(cfg["horizon"]), name=cfg["name"], members=members, cfg=cfg,
                        metrics=metrics, source="colab")
