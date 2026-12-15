from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app" / "streamlit_app.py"


def test_app_runs_without_error():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    assert at.title[0].value == "Régulation du RER B"
    assert any(m.label == "Résolution Gurobi" for m in at.metric)
