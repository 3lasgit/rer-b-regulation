import json
from pathlib import Path

import pandas as pd
import pytest

from rerb.collect.prim_client import (
    COLUMNS,
    PrimError,
    fetch_stop_monitoring,
    parse_stop_monitoring,
)
from rerb.collect.storage import load_passages, save_snapshot

FIXTURE = Path(__file__).parent / "fixtures" / "stop_monitoring.json"


def test_parse_stop_monitoring():
    df = parse_stop_monitoring(json.loads(FIXTURE.read_text()), "STIF:StopPoint:Q:41154:", 3)
    assert list(df.columns) == COLUMNS
    assert len(df) == 2  # le passage sans horaire est ignoré
    assert df["delay_s"].tolist() == [150.0, -30.0]  # départ utilisé si l'arrivée manque
    assert (df["station_order"] == 3).all()
    assert df["journey_ref"].tolist() == ["TRAIN:001", "TRAIN:002"]


def test_missing_api_key_raises():
    with pytest.raises(PrimError, match="PRIM_API_KEY"):
        fetch_stop_monitoring("STIF:StopPoint:Q:41154:", api_key=None)


def test_snapshot_keeps_last_observation(tmp_path):
    df = parse_stop_monitoring(json.loads(FIXTURE.read_text()), "S", 0)
    save_snapshot(df, tmp_path)
    later = df.copy()
    later["recorded_at"] += pd.Timedelta(minutes=1)
    later["delay_s"] += 60
    path = save_snapshot(later, tmp_path)
    stored = pd.read_parquet(path)
    assert len(stored) == 2
    assert stored["delay_s"].tolist() == [210.0, 30.0]


def test_load_falls_back_to_backup(tmp_path, passages):
    backup = tmp_path / "backup.parquet"
    passages.head(100).to_parquet(backup)
    df = load_passages(raw_dir=tmp_path / "raw_vide", backup_file=backup)
    assert df.attrs["source"] == "jeu de secours"
    assert len(df) == 100


def test_load_prefers_collected_data(tmp_path, passages):
    save_snapshot(passages.head(50), tmp_path / "raw")
    df = load_passages(raw_dir=tmp_path / "raw", backup_file=tmp_path / "absent.parquet")
    assert df.attrs["source"].startswith("collecte")


def test_load_without_any_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_passages(raw_dir=tmp_path, backup_file=tmp_path / "absent.parquet")
