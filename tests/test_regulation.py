import numpy as np
import pandas as pd
import pytest

from rerb.regulation.model import RegulationParams, passenger_wait_s, regulate


def arrivals(offsets_s):
    t0 = pd.Timestamp("2026-11-26 17:30", tz="UTC")
    return pd.DataFrame(
        {
            "journey_ref": [f"T{i}" for i in range(len(offsets_s))],
            "predicted_arrival": [t0 + pd.Timedelta(seconds=s) for s in offsets_s],
        }
    )


PARAMS = RegulationParams(headway_target_s=240, headway_min_s=120, hold_max_s=180)


def test_constraints_respected():
    res = regulate(arrivals([0, 100, 500, 560, 1000, 1240]), PARAMS)
    assert res.status == "OPTIMAL"
    t = res.table
    assert (t["retenue_s"] >= 0).all() and (t["retenue_s"] <= PARAMS.hold_max_s).all()  # C1
    assert (t["retenue_s"] % PARAMS.step_s == 0).all()  # retenues par pas de 30 s
    assert (t["intervalle_apres_s"].dropna() >= PARAMS.headway_min_s).all()  # C2


def test_regularity_improves():
    res = regulate(arrivals([0, 100, 500, 560, 1000, 1240]), PARAMS)
    k = res.kpis
    assert k["ecart_type_intervalle_apres_s"] < k["ecart_type_intervalle_avant_s"]
    assert k["attente_moyenne_apres_s"] <= k["attente_moyenne_avant_s"]


def test_regular_service_needs_no_holding():
    res = regulate(arrivals([0, 240, 480, 720]), PARAMS)
    assert res.kpis["retenue_totale_s"] == 0


def test_infeasible_when_trains_too_close():
    # 4 trains arrivant en même temps : 3 x 120 s de retenue nécessaires > 180 s autorisées
    res = regulate(arrivals([0, 0, 0, 0]), PARAMS)
    assert res.status == "INFAISABLE"


@pytest.mark.parametrize(("g", "expected"), [([300, 300], 150.0), ([100, 500], 216.7)])
def test_passenger_wait(g, expected):
    assert passenger_wait_s(np.array(g)) == pytest.approx(expected, abs=0.1)
