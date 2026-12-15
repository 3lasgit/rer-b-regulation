import pandas as pd

from rerb.features import FEATURES


def test_features_present(featured):
    assert set(FEATURES) <= set(featured.columns)


def test_holidays(featured):
    # 11 novembre 2026 : férié, et le 10 est sa veille
    nov11 = featured[featured["date"] == pd.Timestamp("2026-11-11")]
    nov10 = featured[featured["date"] == pd.Timestamp("2026-11-10")]
    assert nov11["ferie"].eq(1).all() and nov11["pointe_matin"].eq(0).all()
    assert nov10["veille_ferie"].eq(1).all()


def test_upstream_delay_is_previous_station(featured):
    j = featured[featured["journey_ref"] == featured["journey_ref"].iloc[0]]
    j = j.sort_values("station_order")
    assert pd.isna(j["upstream_delay_s"].iloc[0])
    assert j["upstream_delay_s"].iloc[1:].tolist() == j["delay_s"].iloc[:-1].tolist()


def test_no_link_between_days(featured):
    first_of_day = featured.sort_values("aimed_arrival").groupby(["date", "stop_ref"]).head(1)
    assert first_of_day["headway_aimed_s"].isna().all()
