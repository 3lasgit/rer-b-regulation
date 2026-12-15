r"""Régulation par retenue en gare : programme linéaire en nombres entiers résolu avec Gurobi.

Pour n trains consécutifs qui arrivent à une gare de régulation aux instants prévus a_i
(horaire théorique + retard prévu), on choisit une retenue h_i = pas * k_i (k_i entier)
pour régulariser les intervalles entre départs d_i = a_i + arrêt + h_i.

    min   \sum_{i>=1} |(d_i - d_{i-1}) - H_cible|  +  w * \sum_i h_i
    s.c.  0 <= h_i <= H_max                       (C1) retenue maximale par train
          d_i - d_{i-1} >= H_min      (i >= 1)    (C2) intervalle minimal de sécurité
          k_i entier

Les valeurs absolues sont linéarisées par des variables d'écart e_i.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB


@dataclass
class RegulationParams:
    headway_target_s: float = 300.0
    headway_min_s: float = 150.0
    hold_max_s: float = 180.0
    step_s: int = 30
    dwell_s: float = 30.0
    hold_weight: float = 0.1
    time_limit_s: float = 5.0


@dataclass
class RegulationResult:
    status: str
    table: pd.DataFrame
    kpis: dict = field(default_factory=dict)
    solve_time_s: float = 0.0


def passenger_wait_s(headways: np.ndarray) -> float:
    """Attente moyenne d'un voyageur arrivant au hasard : sum(g^2) / (2 * sum(g))."""
    g = np.asarray(headways, dtype=float)
    return float((g**2).sum() / (2 * g.sum())) if g.size and g.sum() > 0 else 0.0


def regulate(arrivals: pd.DataFrame, params: RegulationParams | None = None) -> RegulationResult:
    """`arrivals` : une ligne par train avec `journey_ref` et `predicted_arrival` (datetime)."""
    p = params or RegulationParams()
    df = arrivals.sort_values("predicted_arrival").reset_index(drop=True)
    t0 = df["predicted_arrival"].iloc[0]
    a = (df["predicted_arrival"] - t0).dt.total_seconds().to_numpy()
    n = len(a)
    k_max = int(p.hold_max_s // p.step_s)

    start = time.perf_counter()
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("regulation_retenue", env=env) as m:
            m.Params.TimeLimit = p.time_limit_s
            k = m.addVars(n, vtype=GRB.INTEGER, lb=0, ub=k_max, name="k")  # (C1)
            e = m.addVars(range(1, n), lb=0.0, name="ecart")
            d = {i: a[i] + p.dwell_s + p.step_s * k[i] for i in range(n)}
            for i in range(1, n):
                gap = d[i] - d[i - 1]
                m.addConstr(gap >= p.headway_min_s, name=f"intervalle_min_{i}")  # (C2)
                m.addConstr(e[i] >= gap - p.headway_target_s)
                m.addConstr(e[i] >= p.headway_target_s - gap)
            m.setObjective(
                e.sum() + p.hold_weight * p.step_s * k.sum(),
                GRB.MINIMIZE,
            )
            m.optimize()
            elapsed = time.perf_counter() - start

            if m.Status == GRB.INFEASIBLE:
                return RegulationResult("INFAISABLE", df, solve_time_s=elapsed)
            if m.SolCount == 0:
                return RegulationResult(
                    f"SANS SOLUTION (statut {m.Status})", df, solve_time_s=elapsed
                )
            status = "OPTIMAL" if m.Status == GRB.OPTIMAL else "LIMITE DE TEMPS"
            hold = np.array([round(k[i].X) * p.step_s for i in range(n)], dtype=float)

    dep_before = a + p.dwell_s
    dep_after = dep_before + hold
    out = df.copy()
    out["retenue_s"] = hold
    out["depart_prevu"] = t0 + pd.to_timedelta(dep_before, unit="s")
    out["depart_regule"] = t0 + pd.to_timedelta(dep_after, unit="s")
    out["intervalle_avant_s"] = np.r_[np.nan, np.diff(dep_before)]
    out["intervalle_apres_s"] = np.r_[np.nan, np.diff(dep_after)]

    g_before, g_after = np.diff(dep_before), np.diff(dep_after)
    kpis = {
        "ecart_type_intervalle_avant_s": round(float(g_before.std()), 1),
        "ecart_type_intervalle_apres_s": round(float(g_after.std()), 1),
        "intervalle_min_avant_s": round(float(g_before.min()), 1),
        "intervalle_min_apres_s": round(float(g_after.min()), 1),
        "attente_moyenne_avant_s": round(passenger_wait_s(g_before), 1),
        "attente_moyenne_apres_s": round(passenger_wait_s(g_after), 1),
        "retenue_totale_s": float(hold.sum()),
    }
    return RegulationResult(status, out, kpis, elapsed)
