"""Training on the server and loading/saving models in the database."""
import logging
import threading
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update

from ..config import HORIZON_NAMES, settings
from ..db import ModelRecord, SessionLocal, clean_json
from ..ml.modeling import TrainedModel, train_horizon
from . import market_data

log = logging.getLogger(__name__)

_train_lock = threading.Lock()
STATUS = {"running": False, "message": "", "log": [], "error": None, "started_at": None, "finished_at": None}
_cache = {}   # model record id -> TrainedModel


def _status(msg):
    log.info(msg)
    STATUS["message"] = msg
    STATUS["log"] = (STATUS["log"] + [f"{datetime.now(timezone.utc):%H:%M:%S} {msg}"])[-30:]


def save_model(tm: TrainedModel) -> int:
    with SessionLocal() as db:
        db.execute(update(ModelRecord).where(ModelRecord.horizon == tm.horizon, ModelRecord.active.is_(True))
                   .values(active=False))
        rec = ModelRecord(horizon=tm.horizon, name=tm.name, source=tm.source, active=True,
                          trained_until=int(tm.cfg["trained_until"]), config=clean_json(tm.cfg),
                          metrics=clean_json(tm.metrics), blob=tm.to_bytes())
        db.add(rec)
        db.commit()
        return rec.id


def active_records():
    """{horizon: ModelRecord} without the pickled blob loaded into the result dict."""
    with SessionLocal() as db:
        recs = db.execute(select(ModelRecord).where(ModelRecord.active.is_(True))).scalars().all()
        return {r.horizon: r for r in recs}


def load_active_models():
    """{horizon: (record, TrainedModel)} for every horizon with an active model."""
    recs = active_records()
    by_id = {r.id: r for r in recs.values()}
    missing = [rid for rid in by_id if rid not in _cache]
    if missing:
        with SessionLocal() as db:
            rows = db.execute(select(ModelRecord.id, ModelRecord.blob).where(ModelRecord.id.in_(missing))).all()
        for rid, blob in rows:
            r = by_id[rid]
            _cache[rid] = TrainedModel.from_bytes(bytes(blob), r.horizon, r.name, r.metrics, r.source)
    return {h: (rec, _cache[rec.id]) for h, rec in recs.items()}


def horizons_needing_training():
    recs = active_records()
    limit = timedelta(days=settings.retrain_every_days)
    now = datetime.now(timezone.utc)
    out = []
    for h in settings.horizons:
        rec = recs.get(h)
        if rec is None:
            out.append(h)
            continue
        created = rec.created_at if rec.created_at.tzinfo else rec.created_at.replace(tzinfo=timezone.utc)
        old_version = (rec.config or {}).get("version", 0) < 4     # trained before regimes existed
        if rec.source == "server" and (now - created > limit or old_version):
            out.append(h)
    return out


def train_models(horizons=None, folds=None, test_size=None):
    """Train (or retrain) the given horizons, saving each one as soon as it is done.

    Returns {horizon: model name}. Only one training runs at a time.
    """
    if not _train_lock.acquire(blocking=False):
        raise RuntimeError("Training is already running")
    try:
        horizons = list(horizons or settings.horizons)
        STATUS.update(running=True, error=None, started_at=datetime.now(timezone.utc).isoformat(),
                      finished_at=None, log=[])
        _status("Downloading market data")
        market_data.sync_market_data(force=True)
        frame, sources = market_data.load_frame()
        _status(f"Training {', '.join(HORIZON_NAMES[h] for h in horizons)} on {len(frame):,} hours "
                f"({', '.join(sources)})")
        done = {}
        for h in horizons:
            t0 = time.time()
            _status(f"Training {HORIZON_NAMES[h]} model")
            tm = train_horizon(frame, sources, h, folds, test_size, progress=_status)
            save_model(tm)
            acc = tm.metrics["models"][tm.name]["accuracy"]
            _status(f"{HORIZON_NAMES[h]}: saved '{tm.name}' (test accuracy {acc:.1%}) in {time.time() - t0:.0f}s")
            done[h] = tm.name
        _status("Training finished")
        return done
    except Exception as e:
        STATUS["error"] = str(e)
        _status(f"Training failed: {e}")
        raise
    finally:
        STATUS.update(running=False, finished_at=datetime.now(timezone.utc).isoformat())
        _train_lock.release()


def train_in_background(horizons=None):
    if STATUS["running"]:
        return False
    threading.Thread(target=lambda: _safe_train(horizons), daemon=True, name="training").start()
    return True


def _safe_train(horizons):
    try:
        train_models(horizons)
    except Exception:
        log.exception("training failed")
