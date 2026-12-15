"""Tableau de bord : état de la ligne, prévision des retards et régulation proposée.

Lancement : uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from rerb.collect.storage import load_passages
from rerb.features import add_features
from rerb.forecast import model as fm
from rerb.forecast.train import MODEL_FILE
from rerb.pipeline import predict_arrivals, regulate_station
from rerb.regulation.model import RegulationParams

st.set_page_config(page_title="Régulation RER B", layout="wide")


@st.cache_data(show_spinner="Chargement des passages…")
def get_data() -> tuple[pd.DataFrame, str]:
    raw = load_passages()
    return add_features(raw), raw.attrs.get("source", "?")


@st.cache_resource(show_spinner="Chargement du modèle de prévision…")
def get_model(_df: pd.DataFrame):
    if MODEL_FILE.exists():
        return fm.load(MODEL_FILE), None
    X_train, X_test, y_train, y_test = fm.split_by_date(_df)
    model = fm.fit(X_train, y_train)
    return model, fm.error_table(model, X_train, y_train, X_test, y_test)


df, source = get_data()
model, errors = get_model(df)

st.title("Régulation du RER B")
st.caption(f"Source des données : {source}")

# --- Paramètres ---------------------------------------------------------------
with st.sidebar:
    st.header("Paramètres")
    days = sorted(df["date"].dt.date.unique())
    weekdays = [d for d in days if d.weekday() < 5]
    default_day = days.index(weekdays[-1]) if weekdays else len(days) - 1
    day = st.selectbox("Journée", days, index=default_day)
    stations = df.sort_values("station_order")["stop_name"].unique().tolist()
    default_station = stations.index("Bourg-la-Reine") if "Bourg-la-Reine" in stations else 0
    station = st.selectbox("Gare de régulation", stations, index=default_station)
    start_time = st.time_input("À partir de", value=pd.Timestamp("17:30").time())
    n_trains = st.slider("Nombre de trains", 4, 20, 10)
    st.subheader("Contraintes")
    # intervalle cible par défaut : intervalle théorique médian des trains sélectionnés
    sel = df[(df["date"].dt.date == day) & (df["stop_name"] == station)]
    sel = sel[sel["local_time"].dt.time >= start_time].head(n_trains)
    med = sel["headway_aimed_s"].median()
    default_target = int(round(med / 30) * 30) if pd.notna(med) else 300
    target = st.number_input("Intervalle cible (s)", 60, 1200, default_target, step=30)
    h_min = st.number_input("Intervalle minimal de sécurité (s)", 60, 600, 120, step=10)
    h_max = st.number_input("Retenue maximale par train (s)", 0, 600, 180, step=30)

day_df = df[df["date"].dt.date == day]

# --- État de la ligne ---------------------------------------------------------
st.subheader("État de la ligne")
heat = (
    day_df.assign(heure=day_df["local_time"].dt.hour)
    .pivot_table(index="stop_name", columns="heure", values="delay_s", aggfunc="mean")
    .reindex(stations)
    .div(60)
)
fig = px.imshow(
    heat,
    aspect="auto",
    color_continuous_scale="Reds",
    labels={"x": "Heure", "y": "", "color": "Retard moyen (min)"},
)
st.plotly_chart(fig, width="stretch")

# --- Prévision -----------------------------------------------------------------
st.subheader("Prévision des retards")
st_df = predict_arrivals(day_df[day_df["stop_name"] == station], model)
fig = go.Figure()
fig.add_scatter(x=st_df["local_time"], y=st_df["delay_s"], name="Retard observé", mode="lines")
fig.add_scatter(x=st_df["local_time"], y=st_df["retard_prevu_s"], name="Retard prévu", mode="lines")
fig.update_layout(yaxis_title="Retard (s)", xaxis_title=f"{station}, {day}")
st.plotly_chart(fig, width="stretch")
if errors is not None:
    st.dataframe(errors)

# --- Régulation ------------------------------------------------------------------
st.subheader("Régulation proposée")
after = pd.Timestamp.combine(day, start_time)
params = RegulationParams(headway_target_s=target, headway_min_s=h_min, hold_max_s=h_max)
n_available = len(day_df[(day_df["stop_name"] == station) & (day_df["local_time"] >= after)])
if n_available < 2:
    st.warning(
        "Pas assez de trains après cette heure pour réguler : choisissez une heure plus tôt."
    )
    st.stop()
res = regulate_station(df, model, station, after, n_trains, params)

if res.status in ("OPTIMAL", "LIMITE DE TEMPS"):
    k = res.kpis
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Écart-type des intervalles",
        f"{k['ecart_type_intervalle_apres_s']:.0f} s",
        f"{k['ecart_type_intervalle_apres_s'] - k['ecart_type_intervalle_avant_s']:.0f} s",
        delta_color="inverse",
    )
    c2.metric(
        "Attente moyenne voyageur",
        f"{k['attente_moyenne_apres_s']:.0f} s",
        f"{k['attente_moyenne_apres_s'] - k['attente_moyenne_avant_s']:.0f} s",
        delta_color="inverse",
    )
    c3.metric("Retenue totale", f"{k['retenue_totale_s']:.0f} s")
    c4.metric("Résolution Gurobi", f"{res.solve_time_s * 1000:.0f} ms")
    c4.caption(f"Statut : {res.status}")

    t = res.table
    fig = go.Figure()
    fig.add_bar(x=t["journey_ref"], y=t["intervalle_avant_s"], name="Sans régulation")
    fig.add_bar(x=t["journey_ref"], y=t["intervalle_apres_s"], name="Avec régulation")
    fig.add_hline(y=target, line_dash="dash", annotation_text="cible")
    fig.add_hline(y=h_min, line_dash="dot", annotation_text="minimum")
    fig.update_layout(barmode="group", yaxis_title="Intervalle avec le train précédent (s)")
    st.plotly_chart(fig, width="stretch")

    show = t[
        ["journey_ref", "retard_prevu_s", "retenue_s", "intervalle_avant_s", "intervalle_apres_s"]
    ].rename(
        columns={
            "journey_ref": "Train",
            "retard_prevu_s": "Retard prévu (s)",
            "retenue_s": "Retenue (s)",
            "intervalle_avant_s": "Intervalle avant (s)",
            "intervalle_apres_s": "Intervalle après (s)",
        }
    )
    st.dataframe(show, hide_index=True)
else:
    st.error(
        f"Problème {res.status} : les contraintes ne peuvent pas être toutes respectées. "
        "Augmentez la retenue maximale ou baissez l'intervalle minimal."
    )
