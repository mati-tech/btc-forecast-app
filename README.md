# BTC Forecast App

A web app that estimates whether Bitcoin will be **higher (UP) or lower (DOWN)** than the last
hourly close after **1 hour, 4 hours, 1 day and 1 week**, with probabilities, test accuracy and a
live track record.

- **Frontend:** Flutter web (`frontend/`)
- **Backend:** FastAPI + scikit-learn (`backend/`)
- **Database:** PostgreSQL. It stores the market history used for training, the trained models,
  and every forecast with its outcome.
- **Deployment:** one Docker service and one PostgreSQL database on Render (`render.yaml`)

The models come from the research notebook `btc_forecast_v4.ipynb`. The 56 features, the
walk-forward validation, the confidence threshold, the market regimes and the overlap-corrected
accuracy ranges are the same code.

**Version 4: regimes and timeframes.**
- Every hour is labelled **trend up / trend down / range / mixed** (7-day efficiency ratio,
  thresholds from training data).
- The models see the market **top-down**: RSI and trend on 4-hour, daily and weekly candles,
  the 50- and 200-day averages, ADX, and an agreement score.
- Each horizon is tested with the v4 features **and** the older v3 features on the same hours. The
  server keeps whichever has the lower test log loss, so new features are only used when they help.
- A **regime gate** finds regimes where a model's confident calls were not better than a coin flip
  on validation data. In those regimes the app and the bot show **"no signal"**. The server runs the classical models (logistic regression, gradient boosting and
their ensemble), so it fits on a small machine without PyTorch.

> Probabilities are estimates from statistical models trained on past data, for research and
> education. They are not financial advice.

## How it works

```
Flutter web app ──GET /api/forecast──▶ FastAPI (one Docker container)
   (served from the same container)        │
                                           ├─ scheduler: every hour, sync Binance → PostgreSQL,
                                           │  forecast, score old forecasts; retrain weekly
                                           ├─ training: walk-forward test → best model per horizon
                                           └─ PostgreSQL: candles · funding · models · forecasts
```

1. **First start:** the server downloads about 2 years of hourly BTC, ETH, futures, funding-rate
   and 15-minute data from Binance into PostgreSQL. It then trains one model per horizon. For
   each horizon it tests prior, momentum, logistic regression, gradient boosting and an ensemble
   with walk-forward validation, and keeps the one with the lowest test log loss. The web app
   shows a progress screen meanwhile. Each model is saved as soon as it is ready.
2. **Every hour**, about 30 s after the candle closes, the server adds the new candles, makes the
   four forecasts and stores them. It also fills in the outcome of earlier forecasts whose time
   has come, which gives the live track record.
3. **Every 7 days** (`RETRAIN_EVERY_DAYS`) the models are retrained on the newest data.
4. **When someone opens the app**, it shows the four forecasts for the latest closed hour. If the
   scheduler was asleep (Render free plan), the request brings the data up to date first.

## API

| Method | Path | What it returns |
|---|---|---|
| GET | `/api/forecast` | Four forecasts (1h, 4h, 1d, 1w) + market indicators. `503` with progress while the first models train |
| GET | `/api/forecast/{1h\|4h\|1d\|1w}` | One horizon |
| GET | `/api/prices?hours=168` | Hourly closes for the chart |
| GET | `/api/history?horizon=1h&limit=50` | Past forecasts with outcome and ✓/✗ |
| GET | `/api/track-record` | Live accuracy per horizon |
| GET | `/api/models` | Deployed model per horizon, test metrics, comparison of all models |
| GET | `/api/health` | Database, models, training and scheduler status |
| POST | `/api/admin/retrain` | Retrain now (header `X-Admin-Token: <ADMIN_TOKEN>`) |

Interactive docs: `/docs`.

## Deploy on Render

1. Push this repository to GitHub (already done).
2. Render dashboard → **New → Blueprint** → choose `mati-tech/btc-forecast-app` → **Apply**.
   This creates the web service `btc-forecast` (Docker, Frankfurt) and the database
   `btc-forecast-db`, and connects them through `DATABASE_URL`.
3. The first build takes about 10 minutes (Flutter + Python image). Then open the service URL.
   The app shows "preparing its models" for a few minutes on the first start, then the forecasts.

Notes:
- **Keep the region in Europe or Asia.** Binance refuses requests from US servers (HTTP 451).
- **Futures data is off on Render** (`USE_FUTURES=false`): Binance's futures API keeps rate-limiting
  Render's shared IP addresses. The spot data the models use (BTC, ETH, 15-minute candles) works.
- **Free plan limits** ([Render docs](https://render.com/docs/free)):
  - The web service sleeps after 15 minutes without visitors and takes about a minute to wake.
    While it sleeps there are no hourly forecasts, so the track record has gaps. The data itself
    catches up on wake.
  - A free PostgreSQL database **expires 30 days after creation** (14-day grace period).
    Upgrade the database to keep the data.
  - Training is slow on the free CPU: the first start can take 10–20 minutes.
- To retrain on demand, copy `ADMIN_TOKEN` from the service's Environment tab and run:
  `curl -X POST -H "X-Admin-Token: <token>" https://<your-service>.onrender.com/api/admin/retrain`

## Telegram notifications

Set `TELEGRAM_BOT_TOKEN` (from @BotFather) in the service's Environment tab. The bot then posts:

| Forecast | When (Moscow time) | The message also shows |
|---|---|---|
| 4 hours | 00, 04, 08, 12, 16, 20 h | the result of the forecast from 4 hours ago |
| 1 day | daily at 09:00 (`TELEGRAM_DAILY_HOUR`) | yesterday's 1-day forecast result |
| 1 week | Mondays at 09:00 (`TELEGRAM_WEEKLY_DAY`, 0 = Monday) | last week's result |

Forecasts due in the same hour arrive in one message, together with the market regime and the
trend on each timeframe. ⛔ marks a forecast the model is not reliable on in the current regime.
1-hour messages are off by default (too noisy); `TELEGRAM_HORIZONS=1h,4h,1d,1w` turns them on.
Who receives them:
- **Yourself:** open the bot in Telegram and send `/start`.
- **A group:** add the bot to the group. It says hello and posts there from then on.
- **A topic of a group with topics:** add the bot, open the topic and send `/start@YourBotName`
  there. From then on the group's messages go to that topic (the last `/start` decides).

Commands: `/now` (the four current forecasts), `/stats` (live accuracy), `/status` (server health:
models, last hourly run, last message, errors), `/stop`, `/start`, `/help`.
`TELEGRAM_CHAT_ID` adds fixed chat IDs.
`/api/health` shows the bot's status and the number of chats.

On Render's free plan the service sleeps after 15 minutes without visitors, and then no hourly
messages are sent. To keep it awake, let a free service such as cron-job.org or UptimeRobot open
`https://<your-service>.onrender.com/api/health` every 10 minutes. One service running all month
fits into Render's 750 free hours.

## Run locally

Backend (Python 3.12):

```bash
cd backend
pip install -r requirements-dev.txt
# SQLite is used when DATABASE_URL is not set; for PostgreSQL:
# export DATABASE_URL=postgresql://user:password@localhost:5432/btc_forecast
uvicorn app.main:app --reload --port 8000
```

Frontend (Flutter 3.32+), in a second terminal:

```bash
cd frontend
flutter pub get
flutter run -d chrome --dart-define=API_BASE_URL=http://localhost:8000
```

Tests (they use a simulated Binance market, so no network is needed):

```bash
cd backend && pytest -q                 # add DATABASE_URL=... to run them on PostgreSQL
cd frontend && flutter analyze && flutter test
```

Demo mode, which runs the real server against a simulated market (no Binance needed, e.g. when it is
blocked on your network). It trains small demo models in about a minute:

```bash
cd backend && python tests/demo_server.py      # http://localhost:8765 (API)
# serve a Flutter build too:  WEB_DIR=../frontend/build/web python tests/demo_server.py
```

Command line tools:

```bash
python -m app.cli sync                 # download / update market data
python -m app.cli train                # train all horizons (or: --horizons 1 4)
python -m app.cli forecast             # print the current forecasts as JSON
```

## Use models trained in the Colab notebook

The server can load the notebook's `model_v3` folder, as long as the saved models are classical
(logreg, gboost, or their ensemble, not LSTM/Transformer):

```bash
cd backend
DATABASE_URL=<your Render external database URL> \
python -m app.cli import-colab --models /path/to/model_v3 --results /path/to/results_v3
```

Imported models are marked "from Colab" in the app and are not replaced by the weekly retraining.
Use the same scikit-learn version as the server (1.6.1) so the saved models load correctly.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | SQLite file | PostgreSQL connection string (`postgres://…` from Render works) |
| `HISTORY_DAYS` | 1000 | Days of market history kept in the database (2 years + 200-day warm-up) |
| `COMPARE_V3` | true | Also test the v3 feature set and keep the better one |
| `GATE_MIN_N` / `GATE_MAX_ACC` | 40 / 0.50 | Regime gate: confident validation calls needed, and the accuracy at or below which a regime gets "no signal" |
| `TRAIN_WINDOW_DAYS` | 730 | Training uses the most recent 2 years |
| `HALF_LIFE_DAYS` | 365 | Recency weighting of training samples |
| `EVAL_FOLDS` / `TEST_HOURS` | 3 / 720 | Walk-forward test: 3 months of test data |
| `GBOOST_MAX_ITER` | 300 | Gradient-boosting trees |
| `RETRAIN_EVERY_DAYS` | 7 | Automatic retraining interval |
| `USE_ETH` / `USE_15M` | true | Optional data sources |
| `USE_FUTURES` | false | Futures basis and funding features. Off by default: Binance's futures API rate-limits shared cloud IPs such as Render's, and then no forecast can be made. Turn on only on a server with its own IP |
| `AUTO_TRAIN` | true | Train automatically when models are missing or old |
| `SCHEDULER_ENABLED` | true | Hourly background updates |
| `ADMIN_TOKEN` | – | Enables `POST /api/admin/retrain` |
| `CORS_ORIGINS` | `*` | Only needed if the web app is hosted elsewhere |
| `TELEGRAM_BOT_TOKEN` | – | Enables the Telegram bot |
| `TELEGRAM_HORIZONS` | `4h,1d,1w` | Which forecasts the bot posts |
| `TELEGRAM_DAILY_HOUR` / `TELEGRAM_WEEKLY_DAY` | 9 / 0 | Time of the daily and weekly messages |
| `DISPLAY_TZ` | `Europe/Moscow` | Time zone used in Telegram messages |

## Project structure

```
backend/
  app/main.py               FastAPI app and routes; serves the web build at /
  app/db.py                 PostgreSQL schema (SQLAlchemy)
  app/ml/features.py        37 causal features (same as the notebook)
  app/ml/modeling.py        models, metrics, walk-forward test, predictor, Colab import
  app/ml/binance.py         Binance market data
  app/services/             data sync, training, forecasting, hourly scheduler, Telegram bot
  tests/                    model + API tests with a simulated market
frontend/
  lib/main.dart             app and theme
  lib/dashboard.dart        main screen: 4 forecasts, horizon detail, chart, indicators, track record
  lib/api.dart, models.dart API client and data classes
  lib/widgets/              cards, probability bar, price chart, sections
Dockerfile                  builds the web app, then the Python server serving both
render.yaml                 Render blueprint (web service + PostgreSQL)
.github/workflows/ci.yml    tests on PostgreSQL, Flutter analyze/test/build, Docker smoke test,
                            screenshots of the running app (downloadable from each CI run)
```
