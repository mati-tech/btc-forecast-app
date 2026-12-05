"""End-to-end API tests: database, data sync, training, forecasts, scoring.

Runs against SQLite by default and against PostgreSQL when DATABASE_URL points to one (CI).
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

HOUR = 3_600_000


@pytest.fixture(scope="module")
def client():
    from app import db
    from app.main import app
    db.Base.metadata.drop_all(db.engine)
    db.init_db()
    with TestClient(app) as c:
        yield c


def test_before_training(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert client.head("/api/health").status_code == 200       # uptime monitors use HEAD
    assert r.json()["status"] == "ok" and r.json()["models"] == {}

    r = client.get("/api/forecast")
    assert r.status_code == 503
    assert r.json()["detail"]["status"] in ("not_ready", "training")

    assert client.get("/api/forecast/2h").status_code == 404


def test_train_and_forecast(client):
    from app.services import training
    done = training.train_models()
    assert set(done) == {1, 4, 24, 168}

    r = client.get("/api/forecast")
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["base_close"] > 0 and data["price_now"] > 0
    assert [f["horizon"] for f in data["forecasts"]] == ["1h", "4h", "1d", "1w"]
    for f in data["forecasts"]:
        assert f["status"] == "ok", f
        assert 0 < f["p_up"] < 1 and abs(f["p_up"] + f["p_down"] - 1) < 1e-9
        assert f["regime"] in ("trend up", "trend down", "range", "mixed")
        assert f["no_signal"] == (f["regime"] in f["blocked_regimes"])
        assert not (f["no_signal"] and f["confident"])
        assert f["feature_set"] in ("v3", "v4")
        assert f["test"]["gated_coverage"] is not None and len(f["test"]["by_regime"]) == 4
        assert f["direction"] in ("UP", "DOWN")
        assert f["test"]["accuracy"] is not None and f["test"]["ci95"] > 0
    assert data["regime"]["label"] in ("trend up", "trend down", "range", "mixed")
    assert [r["timeframe"] for r in data["timeframes"]] == ["1 hour", "4 hours", "1 day", "1 week"]
    assert data["agreement"]["total"] == 6 and 0 <= data["agreement"]["up"] <= 6
    assert len(data["indicators"]) >= 8

    # second request reuses the stored forecasts
    again = client.get("/api/forecast").json()
    assert [f["p_up"] for f in again["forecasts"]] == [f["p_up"] for f in data["forecasts"]]
    from app.db import Forecast, SessionLocal
    with SessionLocal() as s:
        assert s.execute(select(func.count()).select_from(Forecast)).scalar() == 4

    one = client.get("/api/forecast/1w").json()
    assert one["forecast"]["horizon"] == "1w" and len(one["forecasts"]) == 1


def test_prices_models_and_admin(client):
    prices = client.get("/api/prices", params={"hours": 48}).json()
    assert len(prices) == 48 and prices[-1]["close"] > 0

    models = client.get("/api/models").json()["models"]
    assert all(m["trained"] for m in models)
    assert all(m["feature_set"] in ("v3", "v4") and m["feature_comparison"] for m in models)
    assert set(models[0]["comparison"]) == {"prior", "momentum", "logreg", "gboost", "ensemble"}

    assert client.post("/api/admin/retrain").status_code == 403


def test_scoring_and_track_record(client):
    from app.db import Forecast, SessionLocal
    from app.services import forecasting, market_data
    latest = market_data.latest_candle_open_time()
    with SessionLocal() as s:
        s.add(Forecast(horizon=1, base_open_time=latest - 10 * HOUR, base_close=1.0, p_up=0.6,
                       confident=True, model_id=0, model_name="test"))
        s.add(Forecast(horizon=168, base_open_time=latest - 2 * HOUR, base_close=1.0, p_up=0.6,
                       confident=False, model_id=0, model_name="test"))
        s.commit()
    assert forecasting.score_outcomes() == 1      # the 1-week forecast is not due yet

    hist = client.get("/api/history", params={"horizon": "1h", "limit": 10}).json()
    scored = [h for h in hist if h["model"] == "test"]
    assert scored and scored[0]["correct"] is True and scored[0]["went_up"] is True

    rec = {r["horizon"]: r for r in client.get("/api/track-record").json()}
    assert rec["1h"]["scored"] == 1 and rec["1h"]["accuracy"] == 1.0 and rec["1w"]["scored"] == 0


def test_retrain_replaces_model(client):
    from app.db import ModelRecord, SessionLocal
    from app.services import training
    before = training.active_records()[1].id
    training.train_models([1])
    with SessionLocal() as s:
        active = s.execute(select(ModelRecord).where(ModelRecord.horizon == 1, ModelRecord.active.is_(True))).scalars().all()
    assert len(active) == 1 and active[0].id != before
    f1 = client.get("/api/forecast/1h").json()["forecast"]
    assert f1["status"] == "ok"


def test_optional_source_blocked(client, fake_binance):
    from app.services import market_data
    fake_binance.block_futures = True
    market_data.sync_market_data(force=True)
    errors = market_data.last_sync_errors()
    assert "fut_1h" in errors and "funding" in errors and "btc_1h" not in errors
    assert client.get("/api/health").json()["status"] == "ok"


# --------------------------------------------------------------------------- Telegram

class _TgResp:
    def __init__(self, data):
        self.data, self.status_code, self.text = data, 200, ""

    def json(self):
        return self.data


class FakeTelegram:
    def __init__(self):
        self.sent, self.updates, self.blocked, self.deleted_topics = [], [], set(), set()

    def post(self, url, json=None, timeout=None):
        method = url.rsplit("/", 1)[-1]
        if method == "sendMessage":
            chat, thread = json["chat_id"], json.get("message_thread_id")
            if chat in self.blocked:
                return _TgResp({"ok": False, "error_code": 403, "description": "Forbidden: bot was blocked by the user"})
            if thread in self.deleted_topics:
                return _TgResp({"ok": False, "error_code": 400, "description": "Bad Request: message thread not found"})
            self.sent.append((chat, thread, json["text"]))
            return _TgResp({"ok": True, "result": {}})
        if method == "getUpdates":
            updates, self.updates = self.updates, []
            return _TgResp({"ok": True, "result": updates})
        return _TgResp({"ok": True, "result": {"username": "btc_test_bot"}})


@pytest.fixture()
def telegram(monkeypatch):
    from app.config import settings
    from app.services import notifications
    fake = FakeTelegram()
    monkeypatch.setattr(settings, "telegram_bot_token", "TEST-TOKEN")
    monkeypatch.setattr(settings, "telegram_horizons", "1h,4h,1d,1w")
    monkeypatch.setattr(notifications, "_session", fake)
    monkeypatch.setattr(notifications, "_poll_session", fake)
    return fake


def _msg(update_id, chat, text, topic=None):
    m = {"message_id": update_id, "chat": chat, "text": text}
    if topic:
        m.update(message_thread_id=topic, is_topic_message=True)
    return {"update_id": update_id, "message": m}


ME = {"id": 111, "type": "private", "first_name": "Mati"}
GROUP = {"id": -100222, "type": "supergroup", "title": "BTC friends", "is_forum": True}


def test_telegram_private_chat_and_group(client, telegram):
    from app.services import notifications
    telegram.updates = [
        _msg(1, ME, "/start"),
        {"update_id": 2, "my_chat_member": {"chat": GROUP, "new_chat_member": {"status": "member"}}},
        _msg(3, GROUP, "/now@btc_test_bot"),
        _msg(4, ME, "/stats"),
    ]
    assert notifications.poll_once(timeout=0) == 4
    to_me = [txt for c, th, txt in telegram.sent if c == 111]
    to_group = [(th, txt) for c, th, txt in telegram.sent if c == -100222]
    assert "Subscribed" in to_me[0]
    assert "1 hour" in to_me[1] and "1 week" in to_me[1] and ("UP" in to_me[1] or "DOWN" in to_me[1])
    print("\n--- /now ---\n" + to_me[1])
    assert "Live track record" in to_me[2]
    assert "send /start in the topic" in to_group[0][1]      # the group has topics
    assert to_group[0][0] is None and "1 day" in to_group[1][1]
    assert sorted(notifications.recipients()) == [(-100222, None), (111, None)]


def test_telegram_topic(client, telegram):
    """/start inside a forum topic moves the group's messages into that topic."""
    from app.services import notifications
    telegram.updates = [_msg(10, GROUP, "/start@btc_test_bot", topic=77)]
    notifications.poll_once(timeout=0)
    replies = [(th, txt) for c, th, txt in telegram.sent if c == -100222]
    assert replies[0][0] == 77 and "Subscribed in this topic" in replies[0][1]
    assert replies[1][0] == 77 and "1 hour" in replies[1][1]           # current forecasts, in the topic
    assert (-100222, 77) in notifications.recipients()
    assert (-100222, None) not in notifications.recipients()

    telegram.updates = [_msg(11, ME, "/stop")]
    notifications.poll_once(timeout=0)
    assert notifications.recipients() == [(-100222, 77)]
    assert notifications._get_state("telegram_offset") == "12"


def test_telegram_schedule(monkeypatch):
    from datetime import datetime, timezone
    from app.config import settings
    from app.services.notifications import due_horizons

    def base_for(utc_close):   # base candle opens one hour before it closes
        return int(utc_close.replace(tzinfo=timezone.utc).timestamp() * 1000) - HOUR

    # default: no 1-hour messages
    assert settings.telegram_horizons == "4h,1d,1w"
    assert due_horizons(base_for(datetime(2026, 11, 30, 6))) == [24, 168]      # Monday 09:00 Moscow
    assert due_horizons(base_for(datetime(2026, 12, 1, 6))) == [24]            # Tuesday 09:00
    assert due_horizons(base_for(datetime(2026, 12, 1, 9))) == [4]             # 12:00
    assert due_horizons(base_for(datetime(2026, 12, 1, 10))) == []             # 13:00: nothing
    # with 1-hour switched on
    monkeypatch.setattr(settings, "telegram_horizons", "1h,4h,1d,1w")
    assert due_horizons(base_for(datetime(2026, 11, 30, 6))) == [1, 24, 168]
    assert due_horizons(base_for(datetime(2026, 12, 1, 10))) == [1]


def test_telegram_hourly_message_with_result(client, telegram):
    from app.db import Forecast, SessionLocal
    from app.services import forecasting, market_data, notifications
    with SessionLocal() as s:
        s.add(Forecast(horizon=1, base_open_time=market_data.latest_candle_open_time() - HOUR, base_close=1.0,
                       p_up=0.62, confident=True, model_id=0, model_name="test"))
        s.commit()
    forecasting.score_outcomes()
    notifications._set_state("telegram_last_base", 0)

    assert notifications.notify_new_forecasts() == 1          # the group topic (private chat stopped)
    chat, thread, text = telegram.sent[-1]
    assert (chat, thread) == (-100222, 77)
    assert "close" in text and "1 hour" in text
    assert "Result of" in text and "right" in text
    assert "Market:" in text and "Timeframes:" in text and "signals up" in text
    print("\n--- hourly ---\n" + text)
    assert notifications.notify_new_forecasts() == 0          # never twice for the same hour

    telegram.deleted_topics.add(77)                            # topic deleted: falls back to the main chat
    notifications._set_state("telegram_last_base", 0)
    assert notifications.notify_new_forecasts() == 1
    assert telegram.sent[-1][:2] == (-100222, None)
    assert notifications.recipients() == [(-100222, None)]

    telegram.blocked.add(-100222)                              # the bot was removed from the group
    notifications._set_state("telegram_last_base", 0)
    notifications.notify_new_forecasts()
    assert notifications.recipients() == []


def test_adds_thread_column_to_old_table(tmp_path):
    """Databases created before topics existed get the new column on start."""
    from sqlalchemy import create_engine, inspect, text
    from app import db
    url = f"sqlite:///{tmp_path}/old.db"
    old = create_engine(url)
    with old.begin() as conn:
        conn.execute(text("CREATE TABLE telegram_chats (chat_id BIGINT PRIMARY KEY, title VARCHAR(200), "
                          "kind VARCHAR(20), active BOOLEAN, created_at TIMESTAMP)"))
        conn.execute(text("INSERT INTO telegram_chats VALUES (5, 'x', 'private', 1, '2026-11-28')"))
    original = db.engine.url.render_as_string(hide_password=False)
    try:
        db.reset_engine(url)
        db.init_db()
        cols = {c["name"] for c in inspect(db.engine).get_columns("telegram_chats")}
        assert "thread_id" in cols
        with db.SessionLocal() as s:
            assert s.get(db.TelegramChat, 5).thread_id is None
    finally:
        db.reset_engine(original)


def test_hourly_job_sends_message_even_if_training_fails(client, telegram, monkeypatch):
    """The scheduled message must not depend on training (slow or failing on small servers)."""
    import threading
    from app.services import notifications, scheduler, training
    notifications._set_state("telegram_last_base", 0)
    from app.services.notifications import subscribe
    subscribe(ME)
    started = threading.Event()

    def broken_training(horizons):
        started.set()
        raise RuntimeError("out of memory (test)")

    monkeypatch.setattr(training, "horizons_needing_training", lambda: [168])
    monkeypatch.setattr(training, "train_models", broken_training)
    scheduler.cycle()
    assert any(c == 111 and "close" in txt for c, th, txt in telegram.sent)   # message sent first
    assert started.wait(5)                                                    # training ran in the background

    telegram.updates = [_msg(20, ME, "/status")]
    notifications.poll_once(timeout=0)
    status = telegram.sent[-1][2]
    print("\n--- /status ---\n" + status)
    assert "Server status" in status and "1 hour:" in status and "Chats receiving messages" in status


def test_old_models_are_retrained(client):
    """Models saved before v4 (no regimes) are retrained automatically after the update."""
    from sqlalchemy import update
    from app.db import ModelRecord, SessionLocal
    from app.services import training
    rid = training.active_records()[4].id
    with SessionLocal() as s:
        rec = s.get(ModelRecord, rid)
        cfg = dict(rec.config); cfg["version"] = 3
        s.execute(update(ModelRecord).where(ModelRecord.id == rid).values(config=cfg))
        s.commit()
    assert 4 in training.horizons_needing_training()


def test_missing_old_history_is_backfilled(client):
    """When HISTORY_DAYS grows (v4 needs ~1000 days) the server fetches the older candles once."""
    from sqlalchemy import delete, func, select
    from app.db import Candle, SessionLocal
    from app.services import market_data
    with SessionLocal() as s:
        first = s.execute(select(func.min(Candle.open_time)).where(Candle.source == "btc_1h")).scalar()
        s.execute(delete(Candle).where(Candle.source == "btc_1h", Candle.open_time < first + 10 * 24 * HOUR))
        s.commit()
    market_data._backfilled.clear()
    market_data.sync_market_data(force=True)
    with SessionLocal() as s:
        again = s.execute(select(func.min(Candle.open_time)).where(Candle.source == "btc_1h")).scalar()
    assert again <= first + HOUR
