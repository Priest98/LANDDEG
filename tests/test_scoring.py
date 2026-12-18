import numpy as np
import pandas as pd
import pytest

from landdeg.config import Indicator
from landdeg.scoring import less_is_better, more_is_better, optimum, score_indicator


def test_more_is_better_endpoints_and_midpoint():
    s = more_is_better([0.0, 0.5, 1.25, 2.0, 5.0], lower=0.5, upper=2.0)
    assert np.allclose(s, [0.0, 0.0, 0.5, 1.0, 1.0])


def test_less_is_better_is_mirror():
    x = np.linspace(0, 3, 13)
    assert np.allclose(less_is_better(x, 1, 2), 1 - more_is_better(x, 1, 2))


def test_optimum_trapezoid():
    s = optimum([4.0, 5.25, 6.0, 6.5, 7.0, 7.75, 9.0], 4.5, 6.0, 7.0, 8.5)
    assert np.allclose(s, [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0])


def test_missing_values_stay_missing():
    ind = Indicator("ph_h2o", "optimum", 4.5, 8.5, 1.0, opt_low=6, opt_high=7)
    out = score_indicator(pd.Series([6.5, np.nan]), ind)
    assert out.iloc[0] == 1.0 and np.isnan(out.iloc[1])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(function="bogus", lower=0, upper=1, weight=1),
        dict(function="more_is_better", lower=2, upper=1, weight=1),
        dict(function="optimum", lower=0, upper=1, weight=1),  # missing opt bounds
        dict(function="more_is_better", lower=0, upper=1, weight=-1),
    ],
)
def test_bad_indicator_rejected(kwargs):
    with pytest.raises(ValueError):
        Indicator(name="x", **kwargs)
