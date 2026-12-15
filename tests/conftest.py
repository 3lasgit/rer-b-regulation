import pandas as pd
import pytest

from rerb.simulate import simulate


@pytest.fixture(scope="session")
def passages() -> pd.DataFrame:
    return simulate(start="2026-11-09", days=6, seed=1)
