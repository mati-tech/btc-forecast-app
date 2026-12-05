"""Telegram notifications.

Schedule (Moscow time by default, see DISPLAY_TZ; TELEGRAM_HORIZONS picks which, default 4h,1d,1w):
  1 hour   every hour (off by default: too noisy)
  4 hours  at 00, 04, 08, 12, 16, 20 h
  1 day    every day at TELEGRAM_DAILY_HOUR (09:00)
  1 week   every TELEGRAM_WEEKLY_DAY (Monday) at TELEGRAM_DAILY_HOUR

Each message has the new forecast and the result of the previous forecast of the same horizon
(made exactly 1 h / 4 h / 1 day / 1 week earlier), so every forecast gets checked.

Who receives them: every chat where someone sent /start to the bot, and every group the bot was
added to. In groups with topics, messages go to the topic where /start was sent.
Commands: /start /stop /now /stats /help. TELEGRAM_CHAT_ID can add fixed chats (id or id:topic).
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
from ..ml.features import compute_features
from ..ml.modeling import Predictor
from . import forecasting, market_data, training

log = logging.getLogger(__name__)
_session = requests.Session()          # sending messages
_poll_session = requests.Session()     # long polling (separate: sessions are not thread-safe)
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


def send(chat_id, text, thread_id=None):
    """Send one message (into a forum topic if thread_id is set); handle removed bots and deleted topics."""
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True}
    if thread_id:
        payload["message_thread_id"] = int(thread_id)
    try:
        api("sendMessage", **payload)
        return True
    except TelegramError as e:
        desc = e.description.lower()
        new_id = e.params.get("migrate_to_chat_id")
        if new_id:  # a group was upgraded to a supergroup and got a new id
            _rename_chat(chat_id, int(new_id))
            return send(int(new_id), text, thread_id)
        if thread_id and "thread not found" in desc:  # the topic was deleted: fall back to the main chat
            _set_thread(chat_id, None)
            return send(chat_id, text)
        if e.code in (400, 403) and any(s in desc for s in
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

def _fixed_chats():
    """TELEGRAM_CHAT_ID: comma-separated chat ids, optionally with a topic: -100123:45"""
    out = []
    for item in settings.telegram_chat_ids.replace(";", ",").split(","):
        chat, _, thread = item.strip().partition(":")
        if chat.lstrip("-").isdigit():
            out.append((int(chat), int(thread) if thread.isdigit() else None))
    return out


def recipients():
    """[(chat_id, thread_id)] of every active subscription."""
    with SessionLocal() as db:
        subs = [(c.chat_id, c.thread_id) for c in
                db.execute(select(TelegramChat).where(TelegramChat.active.is_(True))).scalars()]
    return list(dict.fromkeys(subs + _fixed_chats()))


def subscribe(chat, thread_id=None, keep_thread=False):
    """Subscribe a chat. thread_id: the forum topic to post in (the topic where /start was sent)."""
    with SessionLocal() as db:
        rec = db.get(TelegramChat, int(chat["id"]))
        title = chat.get("title") or " ".join(filter(None, [chat.get("first_name"), chat.get("last_name")])) \
            or chat.get("username") or ""
        if rec is None:
            db.add(TelegramChat(chat_id=int(chat["id"]), title=title[:200], kind=chat.get("type", "private"),
                                active=True, thread_id=thread_id))
        else:
            rec.active, rec.title, rec.kind = True, title[:200], chat.get("type", rec.kind)
            if not keep_thread:
                rec.thread_id = thread_id
        db.commit()


def _set_thread(chat_id, thread_id):
    with SessionLocal() as db:
        rec = db.get(TelegramChat, int(chat_id))
        if rec is not None:
            rec.thread_id = thread_id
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
            db.add(TelegramChat(chat_id=new_id, title=rec.title, kind="supergroup", active=True,
                                thread_id=rec.thread_id))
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
    wanted = set(wanted_horizons())
    return [h for h in due if h in wanted]


def wanted_horizons():
    """Horizons the bot posts (TELEGRAM_HORIZONS, default 4h,1d,1w)."""
    return [h for h, code in HORIZON_CODES.items() if code in settings.telegram_horizons.replace(" ", "").split(",")]


def _forecast_line(f, ctx=None):
    up = f.p_up >= 0.5
    p = f.p_up if up else 1 - f.p_up
    target = f.base_open_time + HOUR_MS + f.horizon * HOUR_MS
    when = _hm(target) if f.horizon < 24 else _dhm(target)
    arrow = "🟢 UP" if up else "🔴 DOWN"
    info = (ctx or {}).get("horizons", {}).get(f.horizon, {})
    if info.get("no_signal"):
        return f"⛔ <b>No signal</b>: the model was unreliable in a {info.get('regime')} market (leans {arrow[2:]} {p:.1%}, until {when})"
    conf = " ✅ confident" if f.confident else ""
    return f"{arrow} <b>{p:.1%}</b> until {when}{conf}"


def market_context():
    """Regime, timeframe agreement and per-horizon 'no signal' for the latest candle (for messages)."""
    try:
        models = training.load_active_models()
        if not models:
            return {}
        hours = max(Predictor(tm).history_needed for _, tm in models.values()) + 5
        names = list(dict.fromkeys(s for _, tm in models.values() for s in tm.cfg["sources"]))
        frame, _ = market_data.load_frame(hours=hours, names=names)
        f = compute_features(frame).iloc[-1].to_dict()
        ctx = {"regime": forecasting.market_regime(f, models), **forecasting.timeframe_view(f), "horizons": {}}
        for h, (_, tm) in models.items():
            regime, gated = Predictor(tm).regime(f)
            ctx["horizons"][h] = {"regime": regime, "no_signal": gated}
        return ctx
    except Exception:
        log.exception("market context failed")
        return {}


def _context_lines(ctx):
    lines = []
    reg = ctx.get("regime")
    if reg:
        extra = f" (trend strength ADX {reg['adx']:.0f})" if reg.get("adx") is not None else ""
        lines.append(f"📊 Market: <b>{reg['label']}</b>{extra}")
    agree, tfs = ctx.get("agreement"), ctx.get("timeframes") or []
    if agree and tfs:
        arrows = " · ".join(f"{r['timeframe'].replace(' hours', 'h').replace(' hour', 'h').replace(' day', 'd').replace(' week', 'w')} "
                            f"{'▲' if r['trend'] == 'up' else '▼'}" for r in tfs)
        lines.append(f"🧭 Timeframes: {arrows} ({agree['up']} of {agree['total']} signals up)")
    return lines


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


def build_message(base_open_time, horizons, title=None, ctx=None):
    """Message for the candle that opened at base_open_time, for the given horizons."""
    forecasting.score_outcomes()
    with SessionLocal() as db:
        now_rows = {f.horizon: f for f in db.execute(
            select(Forecast).where(Forecast.base_open_time == base_open_time)).scalars()}
        if not now_rows:
            return None
        close = next(iter(now_rows.values())).base_close
        lines = [title or f"🕐 <b>BTC {_hm(base_open_time + HOUR_MS)} close: {_price(close)}</b>"]
        lines += _context_lines(ctx or {})
        for h in horizons:
            f = now_rows.get(h)
            if f is None:
                continue
            lines += ["", f"<b>{HORIZON_NAMES[h]}</b>", _forecast_line(f, ctx)]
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
        text = build_message(base, horizons, ctx=market_context())
        if not text:
            return 0
        sent = sum(send(chat, text, thread) for chat, thread in recipients())
    STATE["last_sent"] = int(time.time() * 1000)
    return sent


# --------------------------------------------------------------------------- commands

def help_text():
    when = {1: "• 1 hour: every hour", 4: "• 4 hours: every 4 hours (00, 04, 08, 12, 16, 20)",
            24: f"• 1 day: daily at {settings.telegram_daily_hour:02d}:00",
            168: f"• 1 week: Mondays at {settings.telegram_daily_hour:02d}:00"}
    return ("I send Bitcoin forecasts from the BTC Forecast app:\n"
            + "\n".join(when[h] for h in wanted_horizons()) + "\n"
            "Each message shows the market regime, the trend on each timeframe, and whether the previous "
            "forecast was right. ⛔ means no signal: the model was unreliable in the current kind of market.\n\n"
            "/now: the current forecasts\n/stats: how often each forecast was right\n"
            "/stop: stop the messages in this chat\n/start: start them again\n/status: server status\n\n"
            "In a group with topics, send /start in the topic where the forecasts should go.\n\n"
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


def _status_text():
    from . import scheduler, training   # local import: scheduler imports this module
    recs = training.active_records()
    lines = ["🛠 <b>Server status</b>"]
    for h in settings.horizons:
        rec = recs.get(h)
        if rec is None:
            lines.append(f"{HORIZON_NAMES[h]}: not trained")
            continue
        created = rec.created_at if rec.created_at.tzinfo else rec.created_at.replace(tzinfo=timezone.utc)
        lines.append(f"{HORIZON_NAMES[h]}: {rec.name}, trained {_dhm(int(created.timestamp() * 1000))}")
    st = training.STATUS
    if st["running"]:
        lines.append(f"Training now: {html.escape(st['message'])}")
    elif st["error"]:
        lines.append(f"Last training error: {html.escape(st['error'])[:200]}")
    with SessionLocal() as db:
        base = db.execute(select(func.max(Forecast.base_open_time))).scalar()
    if base:
        lines.append(f"Latest forecast: {_dhm(base + HOUR_MS)} close")
    last = scheduler.STATE.get("last_cycle")
    lines.append(f"Hourly job last ran: {_dhm(int(last * 1000)) if last else 'not yet'}")
    if scheduler.STATE.get("last_error"):
        lines.append(f"Hourly job error: {html.escape(scheduler.STATE['last_error'])[:200]}")
    lines.append("Last scheduled message: " + (_dhm(STATE["last_sent"]) if STATE["last_sent"]
                                                else "none since the server started"))
    if STATE["last_error"]:
        lines.append(f"Last Telegram error: {html.escape(STATE['last_error'])[:200]}")
    lines.append(f"Chats receiving messages: {len(recipients())}")
    return "\n".join(lines)


def _now_text():
    data = forecasting.get_forecasts()   # makes sure the newest candle is used
    with SessionLocal() as db:
        base = db.execute(select(func.max(Forecast.base_open_time))).scalar()
    return build_message(base, wanted_horizons(), ctx=market_context(),
                         title=f"📈 <b>Current forecasts from the {_hm(base + HOUR_MS)} close: "
                               f"{_price(data['base_close'])}</b>")


def handle_update(update):
    """Process one update from getUpdates."""
    member = update.get("my_chat_member")
    if member:  # the bot was added to / removed from a chat
        chat, status = member["chat"], member["new_chat_member"]["status"]
        if status in ("member", "administrator"):
            subscribe(chat, keep_thread=True)
            topics = chat.get("is_forum")
            send(chat["id"], "👋 Hello! I will post BTC forecasts here." +
                 ("\n\nThis group has topics: send /start in the topic where you want them." if topics else "") +
                 "\n\n" + help_text())
        elif status in ("left", "kicked"):
            _set_active(chat["id"], False)
        return
    msg = update.get("message") or update.get("channel_post")
    if not msg or "text" not in msg:
        return
    chat = msg["chat"]
    thread = msg.get("message_thread_id") if msg.get("is_topic_message") else None
    reply = lambda text: send(chat["id"], text, thread)  # noqa: E731  answer in the same topic
    cmd = msg["text"].strip().split()[0].split("@")[0].lower() if msg["text"].strip() else ""
    if cmd == "/start":
        subscribe(chat, thread)
        where = " in this topic" if thread else ""
        reply(f"✅ Subscribed{where}. " + help_text())
        try:
            text = _now_text()
            if text:
                reply(text)
        except Exception as e:
            reply(f"The forecasts are not ready yet ({html.escape(str(e))[:200]}). "
                  "On the first start the server needs about 15 minutes.")
    elif cmd == "/stop":
        _set_active(chat["id"], False)
        reply("🔕 Stopped. Send /start to receive the forecasts again.")
    elif cmd in ("/now", "/forecast"):
        try:
            reply(_now_text() or "No forecast yet.")
        except forecasting.NotReady:
            reply("The models are still training. Try again in a few minutes.")
        except Exception as e:
            reply(f"Could not get the forecast: {html.escape(str(e))[:200]}")
    elif cmd == "/stats":
        reply(_stats_text())
    elif cmd == "/status":
        reply(_status_text())
    elif cmd == "/help":
        reply(help_text())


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
    r = _poll_session.post(url, json=payload, timeout=timeout + 15)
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
