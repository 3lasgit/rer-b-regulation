"""Configuration lue dans les variables d'environnement (fichier .env en local).

Aucun secret n'est écrit dans le code : la clé de l'API PRIM est lue dans PRIM_API_KEY.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BACKUP_FILE = DATA_DIR / "backup" / "passages_rer_b.parquet"
MODELS_DIR = ROOT / "models"

PRIM_STOP_MONITORING_URL = "https://prim.iledefrance-mobilites.fr/marketplace/stop-monitoring"

# Arrêts suivis : identifiants SIRI « MonitoringRef » du référentiel des arrêts IDFM,
# séparés par des virgules. Valeur par défaut : La Croix de Berny.
DEFAULT_STOP_REFS = "STIF:StopPoint:Q:41154:"


@dataclass(frozen=True)
class Settings:
    prim_api_key: str | None = field(default_factory=lambda: os.getenv("PRIM_API_KEY"))
    stop_refs: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            s.strip()
            for s in os.getenv("RERB_STOP_REFS", DEFAULT_STOP_REFS).split(",")
            if s.strip()
        )
    )
    poll_seconds: int = field(default_factory=lambda: int(os.getenv("RERB_POLL_SECONDS", "60")))
    raw_dir: Path = field(default_factory=lambda: Path(os.getenv("RERB_RAW_DIR", str(RAW_DIR))))


def get_settings() -> Settings:
    return Settings()
