# Régulation du RER B : données temps réel, prévision des retards, optimisation

[![CI](https://github.com/3lasgit/rer-b-regulation/actions/workflows/ci.yml/badge.svg)](https://github.com/3lasgit/rer-b-regulation/actions/workflows/ci.yml)

Chaîne complète d'aide à la régulation d'une ligne ferroviaire, appliquée au RER B
(tronçon Denfert-Rochereau → Antony) :

1. **Collecte** des prochains passages via l'API PRIM d'Île-de-France Mobilités ;
2. **Prévision** du retard de chaque train à chaque gare avec LightGBM ;
3. **Régulation** : choix des temps de retenue en gare pour régulariser les intervalles,
   formulé en programme linéaire en nombres entiers et résolu avec **Gurobi** ;
4. **Restitution** dans une application Streamlit.

```
API PRIM (SIRI) ──► collecte ──► data/raw/ (Parquet par jour)
                                     │   (repli : data/backup/)
                                     ▼
                           variables explicatives ──► LightGBM ──► arrivées prévues
                                                                        │
                                                                        ▼
                                              Gurobi : retenues en gare ──► Streamlit
```

## Démarrage rapide

Prérequis : [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # environnement et dépendances
uv run rerb-train                         # entraîne le modèle de prévision
uv run streamlit run app/streamlit_app.py # tableau de bord
uv run pytest                             # tests
```

Sans collecte disponible, toute la chaîne tourne sur le jeu de secours `data/backup/`.

## 1. Collecte (`src/rerb/collect/`)

- `prim_client.py` interroge le service *stop-monitoring* de PRIM et transforme la réponse
  SIRI Lite en une ligne par passage : horaire théorique, horaire prévu, retard, train, gare.
- `collector.py` relève les arrêts configurés à intervalle régulier ; `storage.py` écrit un
  fichier Parquet par jour en gardant la dernière observation de chaque passage.
- `load_passages()` charge la collecte réelle si elle existe, **sinon le jeu de secours**,
  pour que la prévision, l'optimisation et l'application ne soient jamais bloquées.

```bash
cp .env.example .env        # puis renseigner PRIM_API_KEY et RERB_STOP_REFS
uv run rerb-collect --minutes 120
```

La clé d'API n'est jamais écrite dans le code : elle est lue dans la variable d'environnement
`PRIM_API_KEY` (fichier `.env` en local, ignoré par Git ; secret du dépôt en CI).

### Jeu de secours

`data/backup/passages_rer_b.parquet` contient **des données simulées** au même schéma que la
collecte : 4 semaines de passages sur 10 gares, retards qui se propagent de gare en gare,
plus forts en pointe, jours fériés et incidents ponctuels. Il est régénérable avec
`uv run rerb-simulate` et sera remplacé par l'historique réel au fil de la collecte.

## 2. Prévision du retard (`src/rerb/forecast/`)

Variables (`features.py`) : créneau horaire codé `hh*100+mm`, jour de la semaine, mois,
jour férié et veille de férié, pointes du matin et du soir, rang de la gare, retard du même
train à la gare précédente, retard du train précédent à la même gare, intervalle théorique.

Modèle (`model.py`) : `LGBMRegressor`, découpage train / test par dates (les 7 derniers jours
en test), tableau d'erreurs comparé à une référence naïve (retard prévu = retard à la gare
précédente), réglage optionnel des hyperparamètres par optimisation bayésienne (hyperopt, TPE) :
`uv run rerb-train --tune 30`.

Résultats sur le jeu de secours (semaine de test) :

| Modèle               | MAE (s) | RMSE (s) |   R²  | Erreurs > 60 s |
|----------------------|--------:|---------:|------:|---------------:|
| LightGBM             |    15,3 |     30,5 | 0,951 |          2,9 % |
| Naïf (retard amont)  |    20,9 |     37,0 | 0,928 |          4,8 % |

## 3. Régulation par retenue en gare (`src/rerb/regulation/`)

On considère $n$ trains consécutifs, numérotés $i = 0, \dots, n-1$ dans leur ordre d'arrivée
à une gare de régulation. Pour chacun, le modèle décide combien de temps le retenir à quai
pour que les départs soient le plus régulièrement espacés possible.

### Notations

| Symbole | Signification | Nature |
|---|---|---|
| $n$ | nombre de trains pris en compte | donnée |
| $a_i$ | instant d'arrivée prévu du train $i$ (horaire théorique + retard prévu par LightGBM) | donnée |
| $s$ | temps d'arrêt normal en gare (30 s) | donnée |
| $p$ | pas de retenue (30 s) : on retient par tranches de 30 s | paramètre |
| $H_{\max}$ | retenue maximale autorisée pour un train | paramètre |
| $H_{\min}$ | intervalle minimal de sécurité entre deux départs | paramètre |
| $H_{\text{cible}}$ | intervalle visé entre deux départs | paramètre |
| $w$ | poids de la pénalité sur les retenues (0,1 par seconde) | paramètre |
| $k_i$ | nombre de pas de retenue du train $i$ (entier positif ou nul) | variable de décision |
| $h_i = p \cdot k_i$ | retenue du train $i$, en secondes | déduite de $k_i$ |
| $d_i = a_i + s + h_i$ | départ régulé du train $i$ | déduite de $k_i$ |
| $e_i$ | écart entre l'intervalle $d_i - d_{i-1}$ et la cible (en valeur absolue) | variable auxiliaire |

### Formulation

Objectif : minimiser la somme des écarts à l'intervalle cible, plus une petite pénalité
sur les retenues pour ne pas retenir les trains inutilement.

```math
\min_{k,\ e} \quad \sum_{i=1}^{n-1} e_i \;+\; w \sum_{i=0}^{n-1} h_i
```

Sous les contraintes :

```math
\begin{aligned}
& 0 \le h_i \le H_{\max} && \forall i && \text{(C1) retenue maximale par train} \\
& d_i - d_{i-1} \ge H_{\min} && \forall i \ge 1 && \text{(C2) intervalle minimal de sécurité} \\
& e_i \ge (d_i - d_{i-1}) - H_{\text{cible}} && \forall i \ge 1 && \\
& e_i \ge H_{\text{cible}} - (d_i - d_{i-1}) && \forall i \ge 1 && \\
& k_i \in \mathbb{N} && \forall i &&
\end{aligned}
```

Les deux contraintes sur $e_i$ remplacent la valeur absolue $|d_i - d_{i-1} - H_{\text{cible}}|$,
qui n'est pas linéaire : comme on minimise $e_i$, il vaut exactement cet écart à l'optimum.
Les $k_i$ étant entiers, c'est un programme linéaire en nombres entiers, résolu avec Gurobi.

Le modèle renvoie le statut (optimal, ou infaisable si les contraintes sont incompatibles),
les retenues par train, et des indicateurs avant / après : écart-type des intervalles,
intervalle minimal, temps de résolution, et attente moyenne d'un voyageur arrivant au hasard
sur le quai, égale à $\sum g^2 / (2 \sum g)$ où $g$ parcourt les intervalles entre départs
consécutifs.

Exemple en pointe (10 trains, Bourg-la-Reine) : écart-type des intervalles de 51 s à 10 s,
résolution en quelques dizaines de millisecondes.

### Limites de cette première version

- l'intervalle entre le train qui précède la fenêtre et le train $0$ n'est pas contraint ;
- le temps d'arrêt $s$ est identique pour tous les trains, il s'annule donc dans les intervalles ;
- l'effet d'une retenue sur les gares suivantes et l'ordre des trains (pas de dépassement)
  sont supposés, pas modélisés.

Licence Gurobi : le paquet `gurobipy` installé par uv inclut une licence restreinte en taille,
suffisante pour ce modèle ; une licence complète n'est utile que pour de grandes instances.

## 4. Application (`app/streamlit_app.py`)

- carte de chaleur des retards moyens par gare et par heure ;
- retards observés et prévus pour la gare choisie ;
- régulation proposée pour les prochains trains : retenues, intervalles avant / après,
  indicateurs, avec paramètres modifiables (intervalle cible, intervalle minimal, retenue
  maximale).

## Qualité

- tests `pytest` : parsing SIRI, stockage et repli sur le jeu de secours, variables,
  modèle vs référence naïve, respect des contraintes et cas infaisable, exécution de l'app ;
- lint et format `ruff` ; CI GitHub Actions à chaque push (`.github/workflows/ci.yml`) ;
- dépendances verrouillées (`uv.lock`), configuration et secrets par variables d'environnement.

## Prochaines étapes

- collecte réelle sur l'ensemble des gares du tronçon et constitution de l'historique ;
- prévision à plusieurs horizons (+10, +20, +30 min) ;
- régulation enrichie : rebroussements anticipés, horizon glissant, charge voyageurs,
  comparaison de solveurs (CBC, HiGHS) et de formulations (programmation par contraintes) ;
- cibles de temps de calcul pour un usage en temps réel.
