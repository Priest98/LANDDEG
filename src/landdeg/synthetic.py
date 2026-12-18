"""Generate a synthetic soil survey for demos and tests.

The data are NOT real measurements. They are drawn so that columns,
units and value ranges resemble a topsoil survey in Nigeria's southern
Guinea savanna, and so that properties co-vary the way real soils do:
a hidden spatial "degradation pressure" field lowers organic matter and
nutrients, raises bulk density and sand, and is patchy in space. That
gives the spatial statistics something real to find.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Approximate bounding box of Niger State, Nigeria (decimal degrees).
BBOX = {"lon_min": 3.6, "lon_max": 7.4, "lat_min": 8.4, "lat_max": 11.4}

LAND_USE_EFFECT = {
    # land use: added degradation pressure (higher = more degraded)
    "Forest/woodland": -0.35,
    "Fallow": -0.10,
    "Cultivated": 0.15,
    "Grazing land": 0.25,
}


def _pressure_field(lon: np.ndarray, lat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Smooth spatial field: a north-south gradient plus a few random hotspots."""
    north = (lat - BBOX["lat_min"]) / (BBOX["lat_max"] - BBOX["lat_min"])
    field = 1.0 * north
    for _ in range(4):
        cx = rng.uniform(BBOX["lon_min"], BBOX["lon_max"])
        cy = rng.uniform(BBOX["lat_min"], BBOX["lat_max"])
        amp = rng.uniform(-0.7, 0.7)
        r = rng.uniform(0.4, 0.9)
        field += amp * np.exp(-((lon - cx) ** 2 + (lat - cy) ** 2) / (2 * r**2))
    return field


def make_survey(n: int = 60, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame of `n` synthetic topsoil samples (0-15 cm)."""
    rng = np.random.default_rng(seed)

    lon = rng.uniform(BBOX["lon_min"], BBOX["lon_max"], n)
    lat = rng.uniform(BBOX["lat_min"], BBOX["lat_max"], n)
    land_use = rng.choice(list(LAND_USE_EFFECT), size=n, p=[0.15, 0.25, 0.40, 0.20])

    p = _pressure_field(lon, lat, rng) + np.vectorize(LAND_USE_EFFECT.get)(land_use)
    p = p + rng.normal(0, 0.12, n)
    p = (p - p.min()) / (p.max() - p.min())  # 0 = least, 1 = most pressure

    def noisy(base, scale):
        return base + rng.normal(0, scale, n)

    sand = np.clip(noisy(55 + 30 * p, 5), 30, 92)
    clay = np.clip(noisy(28 - 18 * p, 3), 4, 40)
    silt = 100 - sand - clay
    silt = np.where(silt < 2, 2, silt)
    sand = 100 - clay - silt  # keep texture summing to exactly 100

    oc = np.clip(noisy(1.9 - 1.5 * p, 0.18), 0.15, 3.0)
    tn = np.clip(oc / rng.normal(11, 1.2, n), 0.01, 0.3)  # C:N around 11
    cec = np.clip(noisy(2.0 + 0.25 * clay + 2.0 * oc, 0.8), 1.5, 25)
    bs = np.clip(noisy(78 - 40 * p, 6), 20, 98)
    exch_k = np.clip(noisy(0.55 - 0.4 * p, 0.07), 0.04, 1.2)
    avail_p = np.clip(rng.lognormal(np.log(16 - 11 * p), 0.3), 1.0, 60)
    ph = np.clip(noisy(6.6 - 1.4 * p, 0.25), 4.3, 8.0)
    bd = np.clip(noisy(1.30 + 0.35 * p, 0.05), 1.1, 1.85)
    slope = np.clip(rng.gamma(2.0, 1.5 + 4 * p), 0.2, 30)

    df = pd.DataFrame(
        {
            "site_id": [f"NS{i + 1:03d}" for i in range(n)],
            "longitude": lon.round(5),
            "latitude": lat.round(5),
            "land_use": land_use,
            "sand": sand.round(1),
            "silt": silt.round(1),
            "clay": clay.round(1),
            "bulk_density": bd.round(2),
            "ph_h2o": ph.round(2),
            "organic_carbon": oc.round(2),
            "total_nitrogen": tn.round(3),
            "avail_p": avail_p.round(1),
            "cec": cec.round(2),
            "exch_k": exch_k.round(2),
            "base_saturation": bs.round(1),
            "slope": slope.round(1),
        }
    )
    # Rounding can push the texture sum a hair off 100; absorb it into silt.
    df["silt"] = (100 - df["sand"] - df["clay"]).round(1)
    return df
