"""Entraîne le modèle de prévision des retards et enregistre le modèle et ses métriques.

Usage : uv run rerb-train [--test-days 7] [--tune 30]
"""

from __future__ import annotations

import argparse
import json
import logging

from rerb.collect.storage import load_passages
from rerb.config import MODELS_DIR
from rerb.features import add_features
from rerb.forecast import model as fm

MODEL_FILE = MODELS_DIR / "lgbm_delay.joblib"
METRICS_FILE = MODELS_DIR / "metrics.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-days", type=int, default=7)
    parser.add_argument("--tune", type=int, default=0, help="nb d'essais hyperopt (0 = aucun)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = add_features(load_passages())
    X_train, X_test, y_train, y_test = fm.split_by_date(df, args.test_days)
    params = fm.tune_hyperopt(X_train, y_train, args.tune) if args.tune else None
    model = fm.fit(X_train, y_train, params)
    table = fm.error_table(model, X_train, y_train, X_test, y_test)
    print(table.to_string())

    fm.save(model, MODEL_FILE)
    METRICS_FILE.write_text(
        json.dumps(
            {
                "source": df.attrs.get("source"),
                "params": params or fm.DEFAULT_PARAMS,
                "test": table.loc["Test"].to_dict(orient="index"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Modèle enregistré : {MODEL_FILE}")


if __name__ == "__main__":
    main()
