"""Settings, read from environment variables (see README for the full list)."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value in (None, "") else int(value)


def _float(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value in (None, "") else float(value)


def normalize_database_url(url: str) -> str:
    """Render and Heroku give postgres:// or postgresql:// URLs; SQLAlchemy needs the driver name."""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


HORIZON_NAMES = {1: "1 hour", 4: "4 hours", 24: "1 day", 168: "1 week"}
HORIZON_CODES = {1: "1h", 4: "4h", 24: "1d", 168: "1w"}
CODE_TO_HOURS = {v: k for k, v in HORIZON_CODES.items()}


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: normalize_database_url(
        os.getenv("DATABASE_URL", "sqlite:///./btc_forecast.db")))
    symbol: str = field(default_factory=lambda: os.getenv("SYMBOL", "BTCUSDT"))
    alt_symbol: str = field(default_factory=lambda: os.getenv("ALT_SYMBOL", "ETHUSDT"))
    horizons: tuple = (1, 4, 24, 168)

    # data sources
    use_eth: bool = field(default_factory=lambda: _bool("USE_ETH", True))
    # Binance's futures API rate-limits and blocks shared cloud IPs (e.g. Render's), and a model that needs
    # futures features cannot forecast without them, so futures data is off unless USE_FUTURES=true.
    use_futures: bool = field(default_factory=lambda: _bool("USE_FUTURES", False))
    use_15m: bool = field(default_factory=lambda: _bool("USE_15M", True))
    spot_base: str = field(default_factory=lambda: os.getenv("SPOT_BASE", "https://data-api.binance.vision"))
    futures_base: str = field(default_factory=lambda: os.getenv("FUTURES_BASE", "https://fapi.binance.com"))
    history_days: int = field(default_factory=lambda: _int("HISTORY_DAYS", 1000))   # 2 years + 200-day warm-up

    # training (same defaults as the notebook)
    train_window_days: int = field(default_factory=lambda: _int("TRAIN_WINDOW_DAYS", 730))
    half_life_days: float = field(default_factory=lambda: _float("HALF_LIFE_DAYS", 365))
    eval_folds: int = field(default_factory=lambda: _int("EVAL_FOLDS", 3))
    test_hours: int = field(default_factory=lambda: _int("TEST_HOURS", 720))
    gboost_max_iter: int = field(default_factory=lambda: _int("GBOOST_MAX_ITER", 300))
    retrain_every_days: float = field(default_factory=lambda: _float("RETRAIN_EVERY_DAYS", 7))
    es_frac: float = 0.10
    cal_frac: float = 0.10
    edge_grid: tuple = (0.0, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
    min_coverage: float = 0.10
    min_train: int = field(default_factory=lambda: _int("MIN_TRAIN_SAMPLES", 3000))
    compare_v3: bool = field(default_factory=lambda: _bool("COMPARE_V3", True))     # also test v3 features
    gate_min_n: int = field(default_factory=lambda: _int("GATE_MIN_N", 40))
    gate_max_acc: float = field(default_factory=lambda: _float("GATE_MAX_ACC", 0.50))

    # server
    scheduler_enabled: bool = field(default_factory=lambda: _bool("SCHEDULER_ENABLED", True))
    auto_train: bool = field(default_factory=lambda: _bool("AUTO_TRAIN", True))
    admin_token: str = field(default_factory=lambda: os.getenv("ADMIN_TOKEN", ""))
    cors_origins: str = field(default_factory=lambda: os.getenv("CORS_ORIGINS", "*"))
    static_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "STATIC_DIR", str(Path(__file__).resolve().parents[2] / "frontend" / "build" / "web"))))
    timezone: str = field(default_factory=lambda: os.getenv("DISPLAY_TZ", "Europe/Moscow"))
    public_url: str = field(default_factory=lambda: os.getenv("PUBLIC_URL", os.getenv("RENDER_EXTERNAL_URL", "")))

    # Telegram notifications (enabled when the bot token is set)
    telegram_bot_token: str = field(default_factory=lambda: (
        os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN") or "").strip())
    telegram_chat_ids: str = field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", ""))   # optional, comma-separated
    telegram_polling: bool = field(default_factory=lambda: _bool("TELEGRAM_POLLING", True))
    telegram_api: str = field(default_factory=lambda: os.getenv("TELEGRAM_API", "https://api.telegram.org"))
    telegram_daily_hour: int = field(default_factory=lambda: _int("TELEGRAM_DAILY_HOUR", 9))     # local time
    telegram_weekly_day: int = field(default_factory=lambda: _int("TELEGRAM_WEEKLY_DAY", 0))     # 0 = Monday
    telegram_horizons: str = field(default_factory=lambda: os.getenv("TELEGRAM_HORIZONS", "4h,1d,1w").lower())

    @property
    def train_window_hours(self):
        return None if self.train_window_days <= 0 else int(self.train_window_days * 24)


settings = Settings()
