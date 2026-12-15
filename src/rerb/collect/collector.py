"""Collecte périodique des prochains passages sur les arrêts configurés.

Usage :
    uv run rerb-collect              # boucle infinie, un relevé par minute
    uv run rerb-collect --once       # un seul relevé
    uv run rerb-collect --minutes 90 # collecte pendant 1 h 30
"""

from __future__ import annotations

import argparse
import logging
import time

import pandas as pd

from rerb.collect.prim_client import PrimError, fetch_stop_monitoring, parse_stop_monitoring
from rerb.collect.storage import save_snapshot
from rerb.config import Settings, get_settings

log = logging.getLogger("rerb.collect")


def collect_once(settings: Settings) -> pd.DataFrame:
    frames = []
    for order, stop_ref in enumerate(settings.stop_refs):
        try:
            payload = fetch_stop_monitoring(stop_ref, settings.prim_api_key)
            frames.append(parse_stop_monitoring(payload, stop_ref, order))
        except PrimError as exc:
            log.warning("%s", exc)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    save_snapshot(df, settings.raw_dir)
    log.info("%d passages relevés sur %d arrêt(s)", len(df), len(settings.stop_refs))
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="un seul relevé")
    parser.add_argument("--minutes", type=float, default=None, help="durée de collecte")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    settings = get_settings()
    end = time.monotonic() + args.minutes * 60 if args.minutes else None
    while True:
        collect_once(settings)
        if args.once or (end is not None and time.monotonic() >= end):
            break
        time.sleep(settings.poll_seconds)


if __name__ == "__main__":
    main()
