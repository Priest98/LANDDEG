"""Combine indicator scores into a Soil Quality Index and a Degradation Index."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Method
from .scoring import score_indicator


def score_all(df: pd.DataFrame, method: Method) -> pd.DataFrame:
    """Return a DataFrame of 0-1 scores, one `score_<name>` column per indicator."""
    missing = [n for n in method.names if n not in df.columns]
    if missing:
        raise KeyError(f"input data is missing indicator columns: {missing}")
    return pd.concat([score_indicator(df[i.name], i) for i in method.indicators], axis=1)


def compute_index(df: pd.DataFrame, method: Method) -> pd.DataFrame:
    """Score every indicator, then compute SQI, DI and degradation class.

    SQI is the weighted mean of available scores. If a sample is missing
    some indicators, the weights of the ones present are renormalised, and
    `n_indicators` records how many were used so thin rows can be filtered.
    """
    scores = score_all(df, method)
    w = pd.Series(method.weights).rename(lambda n: f"score_{n}")

    present = scores.notna()
    weighted = scores.fillna(0.0).mul(w, axis=1).sum(axis=1)
    weight_used = present.mul(w, axis=1).sum(axis=1)

    sqi = weighted / weight_used.replace(0.0, np.nan)
    out = df.copy()
    out = pd.concat([out, scores], axis=1)
    out["n_indicators"] = present.sum(axis=1)
    out["sqi"] = sqi
    out["degradation_index"] = 1.0 - sqi
    out["degradation_class"] = classify(out["degradation_index"], method)
    return out


def classify(di: pd.Series, method: Method) -> pd.Series:
    """Bin the Degradation Index into the method's ordered classes."""
    cat = pd.cut(
        di,
        bins=list(method.class_edges),
        labels=list(method.class_labels),
        right=False,
        include_lowest=True,
        ordered=True,
    )
    # pd.cut with right=False drops values equal to the top edge; put them in the last class.
    top = method.class_edges[-1]
    cat = cat.where(~np.isclose(di, top), method.class_labels[-1])
    return cat


def pca_weights(df: pd.DataFrame, method: Method, min_eigenvalue: float = 1.0) -> dict[str, float]:
    """Data-driven weights from principal component analysis of the scores.

    Keeps components with eigenvalue >= `min_eigenvalue` (Kaiser rule).
    Each indicator's weight is the sum over kept components of
    (component's share of explained variance) x (squared loading), then
    normalised to sum to 1. Indicators that drive the main axes of
    variation therefore get more weight.
    """
    scores = score_all(df, method).dropna()
    if len(scores) < len(method.names) + 1:
        raise ValueError("not enough complete samples for PCA weights")

    z = (scores - scores.mean()) / scores.std(ddof=1).replace(0.0, np.nan)
    z = z.fillna(0.0).to_numpy()

    # Correlation-matrix PCA via SVD of the standardised data.
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    eigvals = s**2 / (z.shape[0] - 1)
    keep = eigvals >= min_eigenvalue
    if not keep.any():
        keep[0] = True

    share = eigvals[keep] / eigvals[keep].sum()
    loadings_sq = vt[keep] ** 2  # rows are unit vectors, so each row sums to 1
    raw = (share[:, None] * loadings_sq).sum(axis=0)
    raw = raw / raw.sum()
    return dict(zip(method.names, raw.round(6), strict=True))
