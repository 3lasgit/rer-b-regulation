"""Stockage des passages collectés (Parquet partitionné par jour) et chargement avec repli.

Si aucune collecte n'est disponible, le chargement se replie sur le jeu de secours
`data/backup/passages_rer_b.parquet`, au même schéma, pour ne jamais bloquer la suite.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from rerb.config import BACKUP_FILE, RAW_DIR

log = logging.getLogger(__name__)

KEY = ["journey_ref", "stop_ref"]


def save_snapshot(df: pd.DataFrame, raw_dir: Path = RAW_DIR) -> Path | None:
    """Ajoute un relevé au fichier du jour, en gardant la dernière observation par passage."""
    if df.empty:
        return None
    day = df["recorded_at"].dropna().dt.strftime("%Y-%m-%d").iloc[0]
    path = Path(raw_dir) / f"date={day}" / "passages.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
    df = df.sort_values("recorded_at").drop_duplicates(KEY, keep="last")
    df.to_parquet(path, index=False)
    return path


def load_passages(raw_dir: Path = RAW_DIR, backup_file: Path = BACKUP_FILE) -> pd.DataFrame:
    """Charge la collecte réelle si elle existe, sinon le jeu de secours."""
    files = sorted(Path(raw_dir).glob("date=*/passages.parquet"))
    if files:
        df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        source = f"collecte ({len(files)} jour(s))"
    elif Path(backup_file).exists():
        df = pd.read_parquet(backup_file)
        source = "jeu de secours"
    else:
        raise FileNotFoundError(
            "Aucune donnée : lancez `uv run rerb-collect` ou `uv run rerb-simulate`."
        )
    df.attrs["source"] = source
    log.info("Données chargées depuis %s : %d passages", source, len(df))
    return df
