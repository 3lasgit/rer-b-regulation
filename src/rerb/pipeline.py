"""Enchaîne prévision et régulation : prochains trains à une gare, arrivées prévues, retenues."""

from __future__ import annotations

import pandas as pd

from rerb.features import FEATURES
from rerb.regulation.model import RegulationParams, RegulationResult, regulate


def next_trains(df: pd.DataFrame, stop_name: str, after: pd.Timestamp, n: int) -> pd.DataFrame:
    """Les n prochains trains attendus à `stop_name` à partir de l'heure locale `after`."""
    sel = df[(df["stop_name"] == stop_name) & (df["local_time"] >= after)]
    return sel.sort_values("aimed_arrival").head(n).copy()


def predict_arrivals(trains: pd.DataFrame, model) -> pd.DataFrame:
    out = trains.copy()
    out["retard_prevu_s"] = model.predict(out[FEATURES]).round()
    out["predicted_arrival"] = out["aimed_arrival"] + pd.to_timedelta(
        out["retard_prevu_s"], unit="s"
    )
    return out


def regulate_station(
    df: pd.DataFrame,
    model,
    stop_name: str,
    after: pd.Timestamp,
    n: int = 10,
    params: RegulationParams | None = None,
) -> RegulationResult:
    trains = predict_arrivals(next_trains(df, stop_name, after, n), model)
    return regulate(trains, params)
