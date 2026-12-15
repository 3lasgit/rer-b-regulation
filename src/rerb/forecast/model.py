"""Modèle LightGBM de prévision du retard (en secondes) d'un train à une gare.

Découpage train / test par dates, tableau d'erreurs (MAE, RMSE, R², part des erreurs
supérieures à 1 min) comparé à une référence naïve, réglage optionnel des
hyperparamètres par optimisation bayésienne (hyperopt, TPE).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

from rerb.features import FEATURES, TARGET

DEFAULT_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "n_estimators": 400,
    "min_child_samples": 20,
    "verbose": -1,
}


def split_by_date(
    df: pd.DataFrame, test_days: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Les `test_days` derniers jours servent de test, le reste d'entraînement."""
    cut = df["date"].max() - pd.Timedelta(days=test_days - 1)
    train, test = df[df["date"] < cut], df[df["date"] >= cut]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def fit(X: pd.DataFrame, y: pd.Series, params: dict | None = None) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**{**DEFAULT_PARAMS, **(params or {})})
    model.fit(X, y)
    return model


def _scores(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    err = np.abs(np.asarray(y_pred) - np.asarray(y_true))
    return {
        "MAE (s)": round(mean_absolute_error(y_true, y_pred), 1),
        "RMSE (s)": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 1),
        "R²": round(r2_score(y_true, y_pred), 3),
        "Erreurs > 60 s (%)": round(float((err > 60).mean() * 100), 1),
    }


def error_table(model, X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Erreurs du modèle sur train et test, et d'une référence naïve
    (retard prévu = retard à la gare précédente, ou celui du train précédent)."""
    rows = {}
    for name, X, y in (("Train", X_train, y_train), ("Test", X_test, y_test)):
        rows[(name, "LightGBM")] = _scores(y, model.predict(X))
        naive = X["upstream_delay_s"].fillna(X["prev_train_delay_s"]).fillna(0)
        rows[(name, "Naïf (retard amont)")] = _scores(y, naive)
    table = pd.DataFrame(rows).T
    table.index.names = ["Données", "Modèle"]
    return table


def tune_hyperopt(X: pd.DataFrame, y: pd.Series, max_evals: int = 30, seed: int = 0) -> dict:
    """Recherche bayésienne (TPE) des hyperparamètres en minimisant la MAE en validation croisée."""
    from hyperopt import STATUS_OK, Trials, fmin, hp, tpe

    space = {
        "learning_rate": hp.loguniform("learning_rate", np.log(0.01), np.log(0.3)),
        "num_leaves": hp.quniform("num_leaves", 8, 128, 1),
        "min_child_samples": hp.quniform("min_child_samples", 5, 100, 1),
    }

    def objective(p):
        params = {
            **p,
            "num_leaves": int(p["num_leaves"]),
            "min_child_samples": int(p["min_child_samples"]),
        }
        model = lgb.LGBMRegressor(**{**DEFAULT_PARAMS, **params})
        mae = -cross_val_score(model, X, y, cv=3, scoring="neg_mean_absolute_error").mean()
        return {"loss": mae, "status": STATUS_OK}

    best = fmin(
        objective,
        space,
        algo=tpe.suggest,
        max_evals=max_evals,
        trials=Trials(),
        rstate=np.random.default_rng(seed),
        show_progressbar=False,
    )
    best["num_leaves"] = int(best["num_leaves"])
    best["min_child_samples"] = int(best["min_child_samples"])
    return best


def save(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path):
    return joblib.load(path)
