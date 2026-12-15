"""Génère le jeu de secours `data/backup/passages_rer_b.parquet`.

Données SIMULÉES, au même schéma que la collecte PRIM : passages des trains en direction
du sud sur le tronçon Denfert-Rochereau → Antony, avec des retards qui se propagent de gare
en gare, plus forts aux heures de pointe, et quelques incidents. Elles servent à développer
et tester la chaîne complète quand la collecte réelle n'est pas disponible.

Usage : uv run rerb-simulate [--start 2026-11-02 --days 28 --seed 7]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from rerb.collect.prim_client import COLUMNS
from rerb.config import BACKUP_FILE

STATIONS = [
    "Denfert-Rochereau",
    "Cité Universitaire",
    "Gentilly",
    "Laplace",
    "Arcueil - Cachan",
    "Bagneux",
    "Bourg-la-Reine",
    "Parc de Sceaux",
    "La Croix de Berny",
    "Antony",
]
RUN_TIME_S = [0, 120, 110, 100, 110, 120, 130, 150, 110, 120]  # temps de parcours cumulés
TZ = "Europe/Paris"


def _headway_s(ts: pd.Timestamp, off_day: bool) -> int:
    h = ts.hour + ts.minute / 60
    if off_day:
        return 600
    if 7 <= h < 9.5 or 16.5 <= h < 19.5:
        return 240
    if h >= 21:
        return 720
    return 480


def simulate(start: str = "2026-11-02", days: int = 28, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fr_holidays = holidays.France(years=range(2025, 2029))
    offsets = np.cumsum(RUN_TIME_S)
    rows = []

    for d in pd.date_range(start, periods=days, freq="D"):
        off_day = d.day_of_week >= 5 or d.date() in fr_holidays
        # un incident certains jours : fenêtre de 30 à 90 min avec retards forts
        incident = None
        if rng.random() < 0.3:
            t0 = d + pd.Timedelta(hours=float(rng.uniform(6.5, 20)))
            incident = (t0, t0 + pd.Timedelta(minutes=float(rng.uniform(30, 90))))

        t = (d + pd.Timedelta(hours=5, minutes=30)).tz_localize(TZ)
        end = (d + pd.Timedelta(hours=24, minutes=30)).tz_localize(TZ)
        n = 0
        prev_delays = None
        while t < end:
            n += 1
            journey = f"SIM:{d:%Y%m%d}:{n:03d}"
            peak = _headway_s(t, off_day) == 240
            delay = rng.exponential(90 if peak else 40)
            if incident and incident[0] <= t.tz_localize(None) <= incident[1]:
                delay += rng.uniform(180, 600)
            for s, name in enumerate(STATIONS):
                if s > 0:
                    # temps d'arrêt allongés en pointe, rattrapage possible hors pointe
                    delay += rng.normal(12 if peak else -3, 15)
                    # effet de train qui suit de trop près (contagion du retard précédent)
                    if prev_delays is not None and prev_delays[s] > delay + 60:
                        delay += 0.3 * (prev_delays[s] - delay)
                delay = max(delay, -60.0)
                aimed = t + pd.Timedelta(seconds=int(offsets[s]))
                expected = aimed + pd.Timedelta(seconds=round(delay))
                rows.append(
                    {
                        "recorded_at": expected - pd.Timedelta(seconds=int(rng.integers(30, 240))),
                        "stop_ref": f"SIM:{s:02d}",
                        "stop_name": name,
                        "station_order": s,
                        "line_ref": "SIM:RER-B",
                        "direction": "Sud",
                        "journey_ref": journey,
                        "aimed_arrival": aimed,
                        "expected_arrival": expected,
                        "delay_s": float(round(delay)),
                    }
                )
                if s == 0:
                    cur = [0.0] * len(STATIONS)
                cur[s] = delay
            prev_delays = cur
            t += pd.Timedelta(seconds=_headway_s(t, off_day))

    df = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("recorded_at", "aimed_arrival", "expected_arrival"):
        df[col] = df[col].dt.tz_convert("UTC")
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-11-02")
    parser.add_argument("--days", type=int, default=28)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=BACKUP_FILE)
    args = parser.parse_args(argv)
    df = simulate(args.start, args.days, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"{len(df)} passages simulés écrits dans {args.out}")


if __name__ == "__main__":
    main()
