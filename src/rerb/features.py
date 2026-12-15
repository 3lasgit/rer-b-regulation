"""Variables explicatives pour la prévision du retard d'un train à une gare.

Même démarche que pour une prévision de volumes : variables calendaires (créneau horaire
codé hh*100+mm, jour, fériés et veilles de fériés, pointes), complétées ici par
les informations temps réel disponibles avant l'arrivée du train (retard en gare précédente,
retard du train précédent à la même gare).
"""

from __future__ import annotations

import holidays
import pandas as pd

TZ = "Europe/Paris"
TARGET = "delay_s"
FEATURES = [
    "hhmm",
    "dow",
    "month",
    "ferie",
    "veille_ferie",
    "pointe_matin",
    "pointe_soir",
    "station_order",
    "upstream_delay_s",
    "prev_train_delay_s",
    "headway_aimed_s",
]


def add_features(passages: pd.DataFrame) -> pd.DataFrame:
    df = passages.copy()
    local = df["aimed_arrival"].dt.tz_convert(TZ)
    df["local_time"] = local.dt.tz_localize(None)
    # journée d'exploitation : les trains après minuit (jusqu'à 3 h) comptent pour la veille
    df["date"] = (df["local_time"] - pd.Timedelta(hours=3)).dt.normalize()
    df["hhmm"] = local.dt.hour * 100 + local.dt.minute
    df["dow"] = local.dt.day_of_week
    df["month"] = local.dt.month

    years = range(int(local.dt.year.min()), int(local.dt.year.max()) + 2)
    fr = holidays.France(years=years)
    dates = df["date"].dt.date
    df["ferie"] = dates.map(lambda x: x in fr).astype(int)
    df["veille_ferie"] = dates.map(lambda x: (x + pd.Timedelta(days=1)) in fr).astype(int)

    h = local.dt.hour + local.dt.minute / 60
    weekday = (df["dow"] < 5) & (df["ferie"] == 0)
    df["pointe_matin"] = (weekday & (h >= 7) & (h < 9.5)).astype(int)
    df["pointe_soir"] = (weekday & (h >= 16.5) & (h < 19.5)).astype(int)

    # retard du même train à la gare précédente (connu avant son arrivée)
    df = df.sort_values(["journey_ref", "station_order"])
    df["upstream_delay_s"] = df.groupby("journey_ref")[TARGET].shift(1)

    # retard et intervalle théorique par rapport au train précédent à la même gare
    df = df.sort_values(["stop_ref", "aimed_arrival"])
    by_stop = df.groupby("stop_ref")
    df["prev_train_delay_s"] = by_stop[TARGET].shift(1)
    df["headway_aimed_s"] = by_stop["aimed_arrival"].diff().dt.total_seconds()
    # pas de lien entre le dernier train d'un jour et le premier du lendemain
    gap = df["headway_aimed_s"] > 3 * 3600
    df.loc[gap, ["prev_train_delay_s", "headway_aimed_s"]] = float("nan")

    return df.sort_values(["aimed_arrival", "station_order"]).reset_index(drop=True)
