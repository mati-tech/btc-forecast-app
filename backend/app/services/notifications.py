"""Telegram notifications.

Schedule (Moscow time by default, see DISPLAY_TZ):
  1 hour   every hour
  4 hours  at 00, 04, 08, 12, 16, 20 h
  1 day    every day at TELEGRAM_DAILY_HOUR (09:00)
  1 week   every TELEGRAM_WEEKLY_DAY (Monday) at TELEGRAM_DAILY_HOUR

Each message has the new forecast and the result of the previous forecast of the same horizon
(made exactly 1 h / 4 h / 1 day / 1 week earlier), so every forecast gets checked.

Who receives them: every chat where someone sent /start to the bot, and every group the bot was
added to. Commands: /start /stop /now /stats /help. TELEGRAM_CHAT_ID can add fixed chats.
"""
import html
import logging
import threading
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
from sqlalchemy import func, select

from ..config import HORIZON_CODES, HORIZON_NAMES, settings
from ..db import AppState, Forecast, SessionLocal, TelegramChat
from ..ml.features import HOUR_MS
from . import forecasting

log = logging.getLogger(__name__)
_session = requests.Session()
_stop = threading.Event()
_send_lock = threading.Lock()
STATE = {"enabled": False, "bot_username": None, "last_error": None, "last_sent": None}


def enabled():
    return bool(settings.telegram_bot_token)


# --------------------------------------------------------------------------- Telegram API

class TelegramError(RuntimeError):
    def __init__(self, code, description, params=None):
        super().__init__(f"Telegram {code}: {description}")
        self.code, self.description, self.params = code, description, params or {}


def api(method, timeout=15, **payload):
    url = f"{settings.telegram_api}/bot{settings.telegram_bot_token}/{method}"
    r = _session.post(url, json=payload, timeout=timeout)
    try:
        data = r.json()
    except ValueError:
        raise TelegramError(r.status_code, r.text[:200])
    if not data.get("ok"):
        raise TelegramError(data.get("error_code", r.status_code), data.get("description", ""), data.get("parameters"))
    return data["result"]


def send(chat_id, text):
    """Send one message; deactivate chats that blocked or removed the bot."""
    try:
        api("sendMessage", chat_id=chat_id, text=text, parse_mode="HTML", disable_web_page_preview=True)
        return True
    except TelegramError as e:
        new_id = e.params.get("migrate_to_chat_id")
        if new_id:  # a group was upgraded to a supergroup and got a new id
            _rename_chat(chat_id, int(new_id))
            return send(int(new_id), text)
        if e.code in (400, 403) and any(s in e.description.lower() for s in
                                         ("blocked", "kicked", "not a member", "chat not found", "deactivated")):
            _set_active(chat_id, False)
        log.warning("telegram send to %s failed: %s", chat_id, e)
        STATE["last_error"] = str(e)
        return False
    except requests.RequestException as e:
        log.warning("telegram send to %s failed: %s", chat_id, e)
        STATE["last_error"] = str(e)
        return False


# --------------------------------------------------------------------------- subscribers

def _fixed_chat_ids():
    return [int(x) for x in settings.telegram_chat_ids.replace(";", ",").split(",") if x.strip().lstrip("-").isdigit()]


def recipients():
    with SessionLocal() as db:
        ids = [c.chat_id for c in db.execute(select(TelegramChat).where(TelegramChat.active.is_(True))).scalars()]
    return list(dict.fromkeys(ids + _fixed_chat_ids()))


def subscribe(chat):
    with SessionLocal() as db:
        rec = db.get(TelegramChat, int(chat["id"]))
        title = chat.get("title") or " ".join(filter(None, [chat.get("first_name"), chat.get("last_name")])) \
            or chat.get("username") or ""
        if rec is None:
            db.add(TelegramChat(chat_id=int(chat["id"]), title=title[:200], kind=chat.get("type", "private"), active=True))
        else:
            rec.active, rec.title, rec.kind = True, title[:200], chat.get("type", rec.kind)
        db.commit()


def _set_active(chat_id, active):
    with SessionLocal() as db:
        rec = db.get(TelegramChat, int(chat_id))
        if rec is not None:
            rec.active = active
            db.commit()


def _rename_chat(old_id, new_id):
    with SessionLocal() as db:
        rec = db.get(TelegramChat, int(old_id))
        if rec is not None:
            db.add(TelegramChat(chat_id=new_id, title=rec.title, kind="supergroup", active=True))
            rec.active = False
            db.commit()


def _get_state(key):
    with SessionLocal() as db:
        rec = db.get(AppState, key)
        return rec.value if rec else None


def _set_state(key, value):
    with SessionLocal() as db:
        rec = db.get(AppState, key)
        if rec is None:
            db.add(AppState(key=key, value=str(value)))
        else:
            rec.value = str(value)
        db.commit()


# --------------------------------------------------------------------------- messages

def _tz():
    try:
        return ZoneInfo(settings.timezone)
    except Exception:
        return timezone.utc


def _local(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone(_tz())


def _hm(ms):
    return _local(ms).strftime("%H:%M")


def _dhm(ms):
    return _local(ms).strftime("%d.%m %H:%M")


def _price(v):
    return f"${v:,.0f}" if v is not None else "–"


def due_horizons(base_open_time):
    """Horizons announced at the close of this candle (its close time decides)."""
    close = _local(base_open_time + HOUR_MS)
    due = [1]
    if close.hour % 4 == 0:
        due.append(4)
    if close.hour == settings.telegram_daily_hour:
        due.append(24)
        if close.weekday() == settings.telegram_weekly_day:
            due.append(168)
    wanted = {h for h, code in HORIZON_CODES.items() if code in settings.telegram_horizons}
    return [h for h in due if h in wanted]


def _forecast_line(f):
    up = f.p_up >= 0.5
    p = f.p_up if up else 1 - f.p_up
    target = f.base_open_time + HOUR_MS + f.horizon * HOUR_MS
    when = _hm(target) if f.horizon < 24 else _dhm(target)
    arrow = "🟢 UP" if up else "🔴 DOWN"
    conf = " ✅ confident" if f.confident else ""
    return f"{arrow} <b>{p:.1%}</b> until {when}{conf}"


def _result_line(f):
    if f.outcome_close is None:
        return None
    up = f.p_up >= 0.5
    p = f.p_up if up else 1 - f.p_up
    move = f.outcome_close / f.base_close - 1
    mark = "✔ right" if f.correct else "✘ wrong"
    when = _hm(f.base_open_time + HOUR_MS) if f.horizon < 24 else _dhm(f.base_open_time + HOUR_MS)
    return (f"Result of {when}: {'UP' if up else 'DOWN'} {p:.1%} → price {move:+.2%} "
            f"({_price(f.base_close)} → {_price(f.outcome_close)}) <b>{mark}</b>")


def _accuracy_30d(db, horizon):
    since = int(time.time() * 1000) - 30 * 24 * HOUR_MS
    rows = db.execute(select(Forecast.correct).where(Forecast.horizon == horizon, Forecast.correct.is_not(None),
                                                     Forecast.base_open_time >= since)).scalars().all()
    if not rows:
        return None
    return sum(bool(r) for r in rows) / len(rows), len(rows)


def build_message(base_open_time, horizons, title=None):
    """Message for the candle that opened at base_open_time, for the given horizons."""
    forecasting.score_outcomes()
    with SessionLocal() as db:
        now_rows = {f.horizon: f for f in db.execute(
            select(Forecast).where(Forecast.base_open_time == base_open_time)).scalars()}
        if not now_rows:
            return None
        close = next(iter(now_rows.values())).base_close
        lines = [title or f"🕐 <b>BTC {_hm(base_open_time + HOUR_MS)} close: {_price(close)}</b>"]
        for h in horizons:
            f = now_rows.get(h)
            if f is None:
                continue
            lines += ["", f"<b>{HORIZON_NAMES[h]}</b>", _forecast_line(f)]
            prev = db.execute(select(Forecast).where(Forecast.horizon == h,
                                                     Forecast.base_open_time == base_open_time - h * HOUR_MS)).scalar()
            res = _result_line(prev) if prev is not None else None
            if res:
                lines.append(res)
            acc = _accuracy_30d(db, h)
            if acc:
                lines.append(f"<i>Last 30 days: {acc[0]:.0%} right ({acc[1]} forecasts)</i>")
    if settings.public_url:
        lines += ["", f'<a href="{html.escape(settings.public_url)}">Open the app</a>']
    return "\n".join(lines)


def notify_new_forecasts():
    """Called after each hourly cycle: announce the forecasts due at the latest candle (once)."""
    if not enabled():
        return 0
    with SessionLocal() as db:
        base = db.execute(select(func.max(Forecast.base_open_time))).scalar()
    if base is None:
        return 0
    with _send_lock:
        last = _get_state("telegram_last_base")
        if last is not None and int(last) >= base:
            return 0
        _set_state("telegram_last_base", base)  # mark first: never send the same hour twice
        horizons = due_horizons(base)
        if not horizons:
            return 0
        text = build_message(base, horizons)
        if not text:
            return 0
        sent = sum(send(chat, text) for chat in recipients())
    STATE["last_sent"] = datetime.now(timezone.utc).isoformat()
    return sent


# --------------------------------------------------------------------------- commands

HELP = ("I send Bitcoin forecasts from the BTC Forecast app:\n"
        "• 1 hour: every hour\n• 4 hours: every 4 hours (00, 04, 08, 12, 16, 20)\n"
        "• 1 day: daily at {d:02d}:00\n• 1 week: Mondays at {d:02d}:00\n"
        "Each message also shows whether the previous forecast was right.\n\n"
        "/now: the four current forecasts\n/stats: how often each forecast was right\n"
        "/stop: stop the messages in this chat\n/start: start them again\n\n"
        "<i>Model estimates for research, not financial advice.</i>")


def _stats_text():
    lines = ["📊 <b>Live track record</b> (all scored forecasts)"]
    for r in forecasting.get_track_record():
        if r["scored"]:
            conf = f", confident {r['confident_accuracy']:.0%} of {r['confident_scored']}" if r["confident_scored"] else ""
            lines.append(f"{r['label']}: {r['accuracy']:.0%} right of {r['scored']}{conf}")
        else:
            lines.append(f"{r['label']}: no scored forecasts yet")
    return "\n".join(lines)


def _now_text():
    data = forecasting.get_forecasts()   # makes sure the newest candle is used
    with SessionLocal() as db:
        base = db.execute(select(func.max(Forecast.base_open_time))).scalar()
    return build_message(base, list(settings.horizons),
                         title=f"📈 <b>Current forecasts from the {_hm(base + HOUR_MS)} close: "
                               f"{_price(data['base_close'])}</b>")


def handle_update(update):
    """Process one update from getUpdates."""
    member = update.get("my_chat_member")
    if member:  # the bot was added to / removed from a chat
        chat, status = member["chat"], member["new_chat_member"]["status"]
        if status in ("member", "administrator"):
            subscribe(chat)
            send(chat["id"], "👋 Hello! I will post BTC forecasts here.\n\n" + HELP.format(d=settings.telegram_daily_hour))
        elif status in ("left", "kicked"):
            _set_active(chat["id"], False)
        return
    msg = update.get("message") or update.get("channel_post")
    if not msg or "text" not in msg:
        return
    chat = msg["chat"]
    cmd = msg["text"].strip().split()[0].split("@")[0].lower() if msg["text"].strip() else ""
    if cmd == "/start":
        subscribe(chat)
        send(chat["id"], "✅ Subscribed. " + HELP.format(d=settings.telegram_daily_hour))
        try:
            text = _now_text()
            if text:
                send(chat["id"], text)
        except Exception as e:
            send(chat["id"], f"The forecasts are not ready yet ({html.escape(str(e))[:200]}). "
                             "On the first start the server needs about 15 minutes.")
    elif cmd == "/stop":
        _set_active(chat["id"], False)
        send(chat["id"], "🔕 Stopped. Send /start to receive the forecasts again.")
    elif cmd in ("/now", "/forecast"):
        try:
            send(chat["id"], _now_text() or "No forecast yet.")
        except forecasting.NotReady:
            send(chat["id"], "The models are still training. Try again in a few minutes.")
        except Exception as e:
            send(chat["id"], f"Could not get the forecast: {html.escape(str(e))[:200]}")
    elif cmd == "/stats":
        send(chat["id"], _stats_text())
    elif cmd == "/help":
        send(chat["id"], HELP.format(d=settings.telegram_daily_hour))


def poll_once(timeout=25):
    offset = _get_state("telegram_offset")
    updates = _get_updates(offset, timeout)
    for u in updates:
        try:
            handle_update(u)
        except Exception:
            log.exception("telegram update failed")
        _set_state("telegram_offset", int(u["update_id"]) + 1)
    return len(updates)


def _get_updates(offset, timeout):
    url = f"{settings.telegram_api}/bot{settings.telegram_bot_token}/getUpdates"
    payload = {"timeout": timeout, "allowed_updates": ["message", "my_chat_member", "channel_post"]}
    if offset:
        payload["offset"] = int(offset)
    r = _session.post(url, json=payload, timeout=timeout + 15)
    data = r.json()
    if not data.get("ok"):
        raise TelegramError(data.get("error_code", r.status_code), data.get("description", ""))
    return data["result"]


def _poll_loop():
    while not _stop.is_set():
        try:
            poll_once()
        except TelegramError as e:
            STATE["last_error"] = str(e)
            if e.code == 401:
                log.error("TELEGRAM_BOT_TOKEN is invalid; Telegram disabled")
                return
            _stop.wait(10 if e.code == 409 else 5)   # 409: another instance is polling (during a deploy)
        except Exception as e:
            STATE["last_error"] = str(e)
            _stop.wait(5)


def start():
    if not enabled():
        return
    try:
        me = api("getMe")
        STATE.update(enabled=True, bot_username=me.get("username"))
        api("deleteWebhook")
        log.info("Telegram bot @%s ready", me.get("username"))
    except Exception as e:
        STATE["last_error"] = str(e)
        log.warning("Telegram not available: %s", e)
        return
    if settings.telegram_polling:
        _stop.clear()
        threading.Thread(target=_poll_loop, daemon=True, name="telegram").start()


def stop():
    _stop.set()
