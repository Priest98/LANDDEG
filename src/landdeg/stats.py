"""Summary statistics for the report."""

from __future__ import annotations

import pandas as pd
from scipy import stats as sps

from .config import Method


def descriptive(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Mean, SD, min, max and coefficient of variation per property."""
    d = df[columns].agg(["count", "mean", "std", "min", "max"]).T
    d["cv_%"] = 100 * d["std"] / d["mean"]
    return d.round(3)


def class_distribution(df: pd.DataFrame, method: Method) -> pd.DataFrame:
    counts = df["degradation_class"].value_counts().reindex(method.class_labels, fill_value=0)
    out = pd.DataFrame({"samples": counts, "percent": (100 * counts / counts.sum()).round(1)})
    out.index.name = "class"
    return out


def by_group(df: pd.DataFrame, group: str, value: str = "degradation_index") -> pd.DataFrame:
    return (
        df.groupby(group, observed=True)[value]
        .agg(samples="count", mean="mean", median="median", sd="std")
        .sort_values("mean", ascending=False)
        .round(3)
    )


def kruskal_by_group(df: pd.DataFrame, group: str, value: str = "degradation_index"):
    """Kruskal-Wallis H test: do groups differ in `value`? (no normality assumption)."""
    samples = [g[value].dropna().to_numpy() for _, g in df.groupby(group, observed=True)]
    samples = [s for s in samples if len(s) > 1]
    if len(samples) < 2:
        return None
    h, p = sps.kruskal(*samples)
    return float(h), float(p)


def loss_contribution(df: pd.DataFrame, method: Method) -> pd.DataFrame:
    """How much each indicator contributes to the overall Degradation Index.

    For indicator j, the quality lost at a sample is weight_j * (1 - score_j);
    summed over j this equals the sample's DI (when no values are missing).
    Averaging over samples and dividing by mean DI gives each indicator's
    share of total degradation, which is what a manager would want to fix first.
    """
    w = pd.Series(method.weights)
    scores = df[[f"score_{n}" for n in method.names]].rename(columns=lambda c: c.removeprefix("score_"))
    lost = (1.0 - scores).mul(w, axis=1).mean()
    out = pd.DataFrame(
        {
            "weight": w,
            "mean_score": scores.mean(),
            "share_of_degradation_%": 100 * lost / lost.sum(),
        }
    )
    return out.sort_values("share_of_degradation_%", ascending=False).round(3)
