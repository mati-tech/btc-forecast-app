"""PostgreSQL schema (SQLAlchemy 2.0). SQLite works too, for local development and tests.

Tables
  candles    hourly / 15-minute candles of every data source (the training data)
  funding    futures funding rates (every 8 hours)
  models     trained models (pickled), with their walk-forward test metrics
  forecasts  every forecast the server made, scored once the outcome is known
  telegram_chats, app_state   Telegram subscribers and small bits of server state
"""
import math
from datetime import datetime, timezone

from sqlalchemy import (JSON, BigInteger, Boolean, DateTime, Float, Integer, LargeBinary, String,
                        UniqueConstraint, create_engine, event, func, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import settings


class Base(DeclarativeBase):
    pass


def utcnow():
    return datetime.now(timezone.utc)


class Candle(Base):
    __tablename__ = "candles"
    source: Mapped[str] = mapped_column(String(16), primary_key=True)        # btc_1h, eth_1h, btc_15m, fut_1h
    open_time: Mapped[int] = mapped_column(BigInteger, primary_key=True)    # ms since epoch, UTC
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float)
    trades: Mapped[float] = mapped_column(Float)
    taker_buy_base: Mapped[float] = mapped_column(Float)


class Funding(Base):
    __tablename__ = "funding"
    funding_time: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    funding_rate: Mapped[float] = mapped_column(Float)


class ModelRecord(Base):
    __tablename__ = "models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    horizon: Mapped[int] = mapped_column(Integer, index=True)
    name: Mapped[str] = mapped_column(String(32))
    source: Mapped[str] = mapped_column(String(16), default="server")       # server | colab
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    trained_until: Mapped[int] = mapped_column(BigInteger)
    config: Mapped[dict] = mapped_column(JSON)
    metrics: Mapped[dict] = mapped_column(JSON)
    blob: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)   # loaded only when needed


class Forecast(Base):
    __tablename__ = "forecasts"
    __table_args__ = (UniqueConstraint("horizon", "base_open_time", name="uq_forecast_horizon_time"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    horizon: Mapped[int] = mapped_column(Integer, index=True)
    base_open_time: Mapped[int] = mapped_column(BigInteger, index=True)     # open time of the last closed candle
    base_close: Mapped[float] = mapped_column(Float)
    p_up: Mapped[float] = mapped_column(Float)
    confident: Mapped[bool] = mapped_column(Boolean)
    model_id: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    outcome_close: Mapped[float | None] = mapped_column(Float, nullable=True)
    correct: Mapped[bool | None] = mapped_column(Boolean, nullable=True)


class TelegramChat(Base):
    """Chats that receive the hourly Telegram messages (private chats and groups)."""
    __tablename__ = "telegram_chats"
    chat_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    title: Mapped[str] = mapped_column(String(200), default="")
    kind: Mapped[str] = mapped_column(String(20), default="private")      # private | group | supergroup | channel
    thread_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)  # forum topic; None = main chat / General
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AppState(Base):
    """Small key/value store (e.g. the last candle announced on Telegram)."""
    __tablename__ = "app_state"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(500))


def _make_engine(url):
    kwargs = {"pool_pre_ping": True, "future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _wal(dbapi_conn, _):  # allow the scheduler thread and requests to work together
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.close()
    return engine


engine = _make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


def init_db():
    Base.metadata.create_all(engine)
    _add_missing_columns()


def _add_missing_columns():
    """Tiny migration: add columns introduced after a table was first created."""
    from sqlalchemy import inspect, text
    added = {"telegram_chats": {"thread_id": "BIGINT"}}
    insp = inspect(engine)
    with engine.begin() as conn:
        for table, cols in added.items():
            if not insp.has_table(table):
                continue
            have = {c["name"] for c in insp.get_columns(table)}
            for name, sqltype in cols.items():
                if name not in have:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sqltype}"))


def reset_engine(url):
    """Used by tests to point the app at another database."""
    global engine
    engine.dispose()
    engine = _make_engine(url)
    SessionLocal.configure(bind=engine)
    return engine


def clean_json(obj):
    """PostgreSQL JSON has no NaN/Infinity: replace them with null (recursively)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if hasattr(obj, "item"):  # numpy scalars
        return clean_json(obj.item())
    return obj


def insert_ignore(session, model, rows, keys):
    """INSERT ... ON CONFLICT DO NOTHING for PostgreSQL and SQLite."""
    if not rows:
        return
    dialect = session.bind.dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:  # pragma: no cover
        raise RuntimeError(f"Unsupported database: {dialect}")
    chunk = 1000
    for i in range(0, len(rows), chunk):
        stmt = insert(model).values(rows[i:i + chunk]).on_conflict_do_nothing(index_elements=keys)
        session.execute(stmt)


def max_open_time(session, source):
    return session.execute(select(func.max(Candle.open_time)).where(Candle.source == source)).scalar()
