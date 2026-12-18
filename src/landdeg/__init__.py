"""landdeg: land degradation hazard assessment from soil survey data."""

from .config import Indicator, Method, load_method
from .index import classify, compute_index, pca_weights
from .scoring import score_indicator

__all__ = [
    "Indicator",
    "Method",
    "classify",
    "compute_index",
    "load_method",
    "pca_weights",
    "score_indicator",
]

__version__ = "0.1.0"
