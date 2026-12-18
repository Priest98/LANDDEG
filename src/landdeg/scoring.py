"""Scoring functions that turn raw soil measurements into 0-1 scores.

All functions are vectorised: they take a pandas Series (or array) and
return the same shape. Missing values stay missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Indicator


def more_is_better(x, lower: float, upper: float) -> np.ndarray:
    """0 at or below `lower`, 1 at or above `upper`, linear in between."""
    x = np.asarray(x, dtype=float)
    return np.clip((x - lower) / (upper - lower), 0.0, 1.0)


def less_is_better(x, lower: float, upper: float) -> np.ndarray:
    """1 at or below `lower`, 0 at or above `upper`, linear in between."""
    return 1.0 - more_is_better(x, lower, upper)


def optimum(x, lower: float, opt_low: float, opt_high: float, upper: float) -> np.ndarray:
    """Trapezoid: 0 outside [lower, upper], 1 inside [opt_low, opt_high]."""
    x = np.asarray(x, dtype=float)
    rising = more_is_better(x, lower, opt_low) if opt_low > lower else (x >= lower).astype(float)
    falling = less_is_better(x, opt_high, upper) if upper > opt_high else (x <= upper).astype(float)
    out = np.minimum(rising, falling)
    out[np.isnan(x)] = np.nan
    return out


def score_indicator(values: pd.Series, ind: Indicator) -> pd.Series:
    """Score one column of measurements with the indicator's function."""
    if ind.function == "more_is_better":
        s = more_is_better(values, ind.lower, ind.upper)
    elif ind.function == "less_is_better":
        s = less_is_better(values, ind.lower, ind.upper)
    else:
        s = optimum(values, ind.lower, ind.opt_low, ind.opt_high, ind.upper)
    return pd.Series(s, index=values.index, name=f"score_{ind.name}")
