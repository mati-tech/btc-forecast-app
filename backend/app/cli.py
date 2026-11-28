"""Command line tools.

  python -m app.cli sync                       download / update market data in the database
  python -m app.cli train [--horizons 1 4]     train models on the server's data
  python -m app.cli forecast                   print the current forecasts
  python -m app.cli import-colab --models PATH/model_v3 [--results PATH/results_v3]
                                               use models trained in the Colab notebook
"""
import argparse
import json
from pathlib import Path

from . import db
from .config import HORIZON_NAMES
from .ml.modeling import load_colab_model
from .services import forecasting, market_data, training


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m app.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync")
    t = sub.add_parser("train")
    t.add_argument("--horizons", type=int, nargs="*", help="e.g. 1 4 24 168 (default: all)")
    sub.add_parser("forecast")
    i = sub.add_parser("import-colab")
    i.add_argument("--models", required=True, help="the notebook's model_v3 folder")
    i.add_argument("--results", help="the notebook's results_v3 folder (for test accuracy)")
    args = p.parse_args(argv)

    db.init_db()
    if args.cmd == "sync":
        print(market_data.sync_market_data(force=True), market_data.last_sync_errors() or "")
    elif args.cmd == "train":
        print(training.train_models(args.horizons))
    elif args.cmd == "forecast":
        print(json.dumps(forecasting.get_forecasts(), indent=2))
    elif args.cmd == "import-colab":
        root = Path(args.models)
        for hdir in sorted(root.glob("h*")):
            if not (hdir / "model_config.json").exists():
                continue
            report = Path(args.results) / hdir.name / "report.json" if args.results else None
            tm = load_colab_model(hdir, report)
            rid = training.save_model(tm)
            print(f"{HORIZON_NAMES.get(tm.horizon, tm.horizon)}: imported '{tm.name}' as model #{rid}")


if __name__ == "__main__":
    main()
