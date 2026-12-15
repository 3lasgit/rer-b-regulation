"""Client de l'API PRIM d'Île-de-France Mobilités (prochains passages, format SIRI Lite)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

from rerb.config import PRIM_STOP_MONITORING_URL

COLUMNS = [
    "recorded_at",
    "stop_ref",
    "stop_name",
    "station_order",
    "line_ref",
    "direction",
    "journey_ref",
    "aimed_arrival",
    "expected_arrival",
    "delay_s",
]


class PrimError(RuntimeError):
    """Erreur d'appel à l'API PRIM (clé absente, HTTP, format inattendu)."""


def _value(obj: Any) -> str | None:
    """SIRI Lite encapsule souvent les textes dans {"value": ...} ou [{"value": ...}]."""
    if obj is None:
        return None
    if isinstance(obj, list):
        return _value(obj[0]) if obj else None
    if isinstance(obj, dict):
        return obj.get("value")
    return str(obj)


def fetch_stop_monitoring(stop_ref: str, api_key: str | None, timeout: float = 10.0) -> dict:
    if not api_key:
        raise PrimError("PRIM_API_KEY absente : renseignez-la dans .env (voir .env.example).")
    resp = requests.get(
        PRIM_STOP_MONITORING_URL,
        params={"MonitoringRef": stop_ref},
        headers={"apikey": api_key, "Accept": "application/json"},
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise PrimError(f"PRIM HTTP {resp.status_code} pour {stop_ref}")
    return resp.json()


def parse_stop_monitoring(payload: dict, stop_ref: str, station_order: int) -> pd.DataFrame:
    """Transforme une réponse SIRI en une ligne par passage de train à l'arrêt."""
    try:
        deliveries = payload["Siri"]["ServiceDelivery"]["StopMonitoringDelivery"]
    except (KeyError, TypeError) as exc:
        raise PrimError("Réponse PRIM au format inattendu") from exc

    rows = []
    for delivery in deliveries:
        for visit in delivery.get("MonitoredStopVisit", []) or []:
            journey = visit.get("MonitoredVehicleJourney", {})
            call = journey.get("MonitoredCall", {})
            aimed = call.get("AimedArrivalTime") or call.get("AimedDepartureTime")
            expected = call.get("ExpectedArrivalTime") or call.get("ExpectedDepartureTime")
            if not aimed or not expected:
                continue
            rows.append(
                {
                    "recorded_at": visit.get("RecordedAtTime"),
                    "stop_ref": stop_ref,
                    "stop_name": _value(call.get("StopPointName")),
                    "station_order": station_order,
                    "line_ref": _value(journey.get("LineRef")),
                    "direction": _value(journey.get("DirectionName"))
                    or _value(journey.get("DirectionRef")),
                    "journey_ref": _value(
                        (journey.get("FramedVehicleJourneyRef") or {}).get("DatedVehicleJourneyRef")
                    ),
                    "aimed_arrival": aimed,
                    "expected_arrival": expected,
                }
            )

    df = pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "delay_s"])
    for col in ("recorded_at", "aimed_arrival", "expected_arrival"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    df["delay_s"] = (df["expected_arrival"] - df["aimed_arrival"]).dt.total_seconds()
    return df[COLUMNS]
