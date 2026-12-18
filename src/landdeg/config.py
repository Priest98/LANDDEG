"""Load and validate the method file (thresholds, weights, classes)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

VALID_FUNCTIONS = {"more_is_better", "less_is_better", "optimum"}


@dataclass(frozen=True)
class Indicator:
    """One soil property and how it is scored."""

    name: str
    function: str
    lower: float
    upper: float
    weight: float
    label: str = ""
    unit: str = ""
    opt_low: float | None = None
    opt_high: float | None = None

    def __post_init__(self) -> None:
        if self.function not in VALID_FUNCTIONS:
            raise ValueError(f"{self.name}: function must be one of {sorted(VALID_FUNCTIONS)}, got {self.function!r}")
        if not self.lower < self.upper:
            raise ValueError(f"{self.name}: lower ({self.lower}) must be < upper ({self.upper})")
        if self.weight < 0:
            raise ValueError(f"{self.name}: weight must be non-negative")
        if self.function == "optimum":
            if self.opt_low is None or self.opt_high is None:
                raise ValueError(f"{self.name}: optimum scoring needs opt_low and opt_high")
            if not (self.lower <= self.opt_low <= self.opt_high <= self.upper):
                raise ValueError(f"{self.name}: need lower <= opt_low <= opt_high <= upper")


@dataclass(frozen=True)
class Method:
    """A complete scoring method: indicators plus degradation classes."""

    indicators: tuple[Indicator, ...]
    class_edges: tuple[float, ...]
    class_labels: tuple[str, ...]
    name: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.indicators:
            raise ValueError("method has no indicators")
        if len(self.class_labels) != len(self.class_edges) - 1:
            raise ValueError("need exactly one class label per pair of class edges")
        if list(self.class_edges) != sorted(self.class_edges):
            raise ValueError("class edges must be increasing")
        total = sum(i.weight for i in self.indicators)
        if total <= 0:
            raise ValueError("indicator weights sum to zero")

    @property
    def names(self) -> list[str]:
        return [i.name for i in self.indicators]

    @property
    def weights(self) -> dict[str, float]:
        """Weights normalised to sum to 1."""
        total = sum(i.weight for i in self.indicators)
        return {i.name: i.weight / total for i in self.indicators}

    def with_weights(self, weights: dict[str, float]) -> Method:
        """Return a copy of this method with new indicator weights."""
        new = tuple(Indicator(**{**i.__dict__, "weight": float(weights[i.name])}) for i in self.indicators)
        return Method(new, self.class_edges, self.class_labels, self.name, self.meta)


def load_method(path: str | Path) -> Method:
    """Read a TOML method file into a validated Method."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)

    try:
        ind_raw = raw["indicators"]
        classes = raw["classes"]
    except KeyError as exc:
        raise ValueError(f"method file is missing the [{exc.args[0]}] section") from exc

    indicators = tuple(Indicator(name=name, **spec) for name, spec in ind_raw.items())
    meta = raw.get("meta", {})
    return Method(
        indicators=indicators,
        class_edges=tuple(float(e) for e in classes["edges"]),
        class_labels=tuple(classes["labels"]),
        name=meta.get("name", ""),
        meta=meta,
    )
