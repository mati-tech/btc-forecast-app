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
        assert f["direction"] in ("UP", "DOWN")
        assert f["test"]["accuracy"] is not None and f["test"]["ci95"] > 0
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
        self.sent, self.updates, self.blocked = [], [], set()

    def post(self, url, json=None, timeout=None):
        method = url.rsplit("/", 1)[-1]
        if method == "sendMessage":
            if json["chat_id"] in self.blocked:
                return _TgResp({"ok": False, "error_code": 403, "description": "Forbidden: bot was blocked by the user"})
            self.sent.append((json["chat_id"], json["text"]))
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
    monkeypatch.setattr(notifications, "_session", fake)
    return fake


def _msg(update_id, chat, text):
    return {"update_id": update_id, "message": {"message_id": update_id, "chat": chat, "text": text}}


def test_telegram_commands_private_and_group(client, telegram):
    from app.services import notifications
    me = {"id": 111, "type": "private", "first_name": "Mati"}
    group = {"id": -222, "type": "group", "title": "BTC friends"}
    telegram.updates = [
        _msg(1, me, "/start"),
        {"update_id": 2, "my_chat_member": {"chat": group, "new_chat_member": {"status": "member"}}},
        _msg(3, group, "/now@btc_test_bot"),
        _msg(4, me, "/stats"),
    ]
    assert notifications.poll_once(timeout=0) == 4
    to_me = [t for c, t in telegram.sent if c == 111]
    to_group = [t for c, t in telegram.sent if c == -222]
    assert "Subscribed" in to_me[0]
    assert "1 hour" in to_me[1] and "1 week" in to_me[1] and ("UP" in to_me[1] or "DOWN" in to_me[1])
    print("\n--- /now ---\n" + to_me[1])
    assert "Live track record" in to_me[2]
    assert "Hello" in to_group[0] and "1 day" in to_group[1]
    assert sorted(notifications.recipients()) == [-222, 111]

    telegram.updates = [_msg(5, me, "/stop")]
    notifications.poll_once(timeout=0)
    assert notifications.recipients() == [-222]
    assert notifications._get_state("telegram_offset") == "6"


def test_telegram_schedule():
    from datetime import datetime, timezone
    from app.services.notifications import due_horizons

    def base_for(utc_close):   # base candle opens one hour before it closes
        return int(utc_close.replace(tzinfo=timezone.utc).timestamp() * 1000) - HOUR

    assert due_horizons(base_for(datetime(2026, 11, 30, 6))) == [1, 24, 168]   # Monday 09:00 Moscow
    assert due_horizons(base_for(datetime(2026, 12, 1, 6))) == [1, 24]         # Tuesday 09:00
    assert due_horizons(base_for(datetime(2026, 12, 1, 9))) == [1, 4]          # 12:00
    assert due_horizons(base_for(datetime(2026, 12, 1, 10))) == [1]            # 13:00


def test_telegram_hourly_message_with_result(client, telegram):
    from app.db import Forecast, SessionLocal
    from app.services import forecasting, market_data, notifications
    with SessionLocal() as s:
        s.add(Forecast(horizon=1, base_open_time=market_data.latest_candle_open_time() - HOUR, base_close=1.0,
                       p_up=0.62, confident=True, model_id=0, model_name="test"))
        s.commit()
    forecasting.score_outcomes()
    notifications._set_state("telegram_last_base", 0)

    assert notifications.notify_new_forecasts() == 1          # the group (private chat stopped)
    text = telegram.sent[-1][1]
    assert "close" in text and "1 hour" in text
    assert "Result of" in text and "right" in text
    print("\n--- hourly ---\n" + text)
    assert notifications.notify_new_forecasts() == 0          # never twice for the same hour

    telegram.blocked.add(-222)                                 # the bot was removed from the group
    notifications._set_state("telegram_last_base", 0)
    notifications.notify_new_forecasts()
    assert notifications.recipients() == []
