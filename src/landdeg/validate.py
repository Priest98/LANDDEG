"""Data quality checks to run before any index is computed.

Bad lab values are the most common way a soil index goes wrong, so the
pipeline refuses to score data that fails hard checks and reports soft
problems (missing values, implausible ranges) in the run summary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# Plausible physical ranges for topsoil measurements. Values outside these
# are almost always unit or transcription errors, not real soils.
PLAUSIBLE = {
    "sand": (0, 100),
    "silt": (0, 100),
    "clay": (0, 100),
    "bulk_density": (0.8, 2.0),
    "ph_h2o": (3.0, 10.0),
    "organic_carbon": (0.0, 15.0),
    "total_nitrogen": (0.0, 1.5),
    "avail_p": (0.0, 300.0),
    "cec": (0.0, 80.0),
    "exch_k": (0.0, 5.0),
    "base_saturation": (0.0, 100.0),
    "slope": (0.0, 100.0),
}

REQUIRED_ID_COLUMNS = ["site_id", "longitude", "latitude"]


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_markdown(self) -> str:
        lines = ["## Data checks", ""]
        if not self.errors and not self.warnings:
            return "\n".join(lines + ["All checks passed.", ""])
        lines += [f"- **Error:** {e}" for e in self.errors]
        lines += [f"- Warning: {w}" for w in self.warnings]
        return "\n".join(lines + [""])


def validate(df: pd.DataFrame, indicator_names: list[str]) -> ValidationReport:
    rep = ValidationReport()

    for col in REQUIRED_ID_COLUMNS:
        if col not in df.columns:
            rep.errors.append(f"missing required column `{col}`")
    missing_ind = [c for c in indicator_names if c not in df.columns]
    if missing_ind:
        rep.errors.append(f"missing indicator columns: {', '.join(missing_ind)}")
    if rep.errors:
        return rep

    dupes = df["site_id"][df["site_id"].duplicated()].unique()
    if len(dupes):
        rep.errors.append(f"duplicate site_id values: {', '.join(map(str, dupes[:10]))}")

    if not df["longitude"].between(-180, 180).all() or not df["latitude"].between(-90, 90).all():
        rep.errors.append("coordinates out of range; expected decimal degrees (WGS84)")

    for col, (lo, hi) in PLAUSIBLE.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        n_bad_type = values.isna().sum() - df[col].isna().sum()
        if n_bad_type:
            rep.errors.append(f"`{col}` has {n_bad_type} non-numeric value(s)")
        out = df.loc[~values.between(lo, hi) & values.notna(), "site_id"]
        if len(out):
            rep.warnings.append(
                f"`{col}` outside plausible range {lo}-{hi} at site(s): {', '.join(map(str, out.head(10)))}"
            )

    for col in indicator_names:
        n = int(df[col].isna().sum())
        if n:
            rep.warnings.append(f"`{col}` missing in {n} of {len(df)} samples")

    if {"sand", "silt", "clay"} <= set(df.columns):
        total = df[["sand", "silt", "clay"]].sum(axis=1, min_count=3)
        off = df.loc[(total - 100).abs() > 2, "site_id"]
        if len(off):
            rep.warnings.append(
                "sand + silt + clay is not within 2% of 100 at site(s): " + ", ".join(map(str, off.head(10)))
            )

    return rep
