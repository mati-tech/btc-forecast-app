"""Demo mode: run the real server against a simulated Binance market (no internet needed).

Useful to try the app locally or when Binance is blocked:

    cd backend
    python tests/demo_server.py                 # API on http://localhost:8765
    WEB_DIR=../frontend/build/web python tests/demo_server.py   # also serve a Flutter build

It trains small models on synthetic data in about a minute (SQLite, file demo.db).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import requests  # noqa: E402
from conftest import FakeBinance, make_market  # noqa: E402  (conftest sets small test settings)

os.environ.update({
    "DATABASE_URL": os.environ.get("DEMO_DATABASE_URL", "sqlite:///./demo.db"),
    "SCHEDULER_ENABLED": "true",
    "STATIC_DIR": os.environ.get("WEB_DIR", "/nonexistent"),
    "GBOOST_MAX_ITER": "60",
})

fake = FakeBinance(make_market())
requests.Session.get = lambda self, url, params=None, timeout=None: fake.get(url, params, timeout)

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8765")), workers=1)
