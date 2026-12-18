"""Spatial side of the analysis, built on geopandas.

- Turn sample tables into projected GeoDataFrames
- Global Moran's I to test whether degradation clusters in space
- Inverse-distance-weighted (IDW) interpolation to a grid surface
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd


def to_geodataframe(df: pd.DataFrame, lon: str = "longitude", lat: str = "latitude") -> gpd.GeoDataFrame:
    """WGS84 points from longitude/latitude columns."""
    return gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df[lon], df[lat]), crs="EPSG:4326")


def project(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Reproject to the local UTM zone so distances are in metres."""
    return gdf.to_crs(gdf.estimate_utm_crs())


def _coords(gdf_m: gpd.GeoDataFrame) -> np.ndarray:
    return np.column_stack([gdf_m.geometry.x.to_numpy(), gdf_m.geometry.y.to_numpy()])


def _distance_matrix(xy: np.ndarray) -> np.ndarray:
    diff = xy[:, None, :] - xy[None, :, :]
    return np.sqrt((diff**2).sum(axis=-1))


@dataclass
class MoranResult:
    statistic: float
    expected: float
    p_value: float
    z_score: float
    permutations: int
    threshold_km: float

    def describe(self) -> str:
        if self.p_value < 0.05:
            pattern = "clustered" if self.statistic > self.expected else "dispersed"
            verdict = f"significantly {pattern} (p = {self.p_value:.3f})"
        else:
            verdict = f"not significantly different from random (p = {self.p_value:.3f})"
        return (
            f"Moran's I = {self.statistic:.3f} (expected {self.expected:.3f} under randomness), "
            f"z = {self.z_score:.2f}; degradation is {verdict}. "
            f"Neighbours within {self.threshold_km:.0f} km, inverse-distance weights, "
            f"{self.permutations} permutations."
        )


def morans_i(
    gdf_m: gpd.GeoDataFrame,
    column: str,
    threshold_km: float | None = None,
    permutations: int = 999,
    seed: int = 0,
) -> MoranResult:
    """Global Moran's I with a permutation test.

    Weights are inverse distance for pairs closer than `threshold_km`
    (default: the smallest distance that gives every point a neighbour),
    row-standardised.
    """
    data = gdf_m[[column, "geometry"]].dropna()
    x = data[column].to_numpy(dtype=float)
    n = len(x)
    if n < 5:
        raise ValueError("need at least 5 samples for Moran's I")

    d = _distance_matrix(_coords(data)) / 1000.0
    np.fill_diagonal(d, np.inf)
    if threshold_km is None:
        threshold_km = float(np.ceil(d.min(axis=1).max()))

    w = np.where(d <= threshold_km, 1.0 / d, 0.0)
    row_sums = w.sum(axis=1, keepdims=True)
    w = np.divide(w, row_sums, out=np.zeros_like(w), where=row_sums > 0)

    def stat(values: np.ndarray) -> float:
        z = values - values.mean()
        return (n / w.sum()) * (z @ w @ z) / (z @ z)

    observed = stat(x)
    rng = np.random.default_rng(seed)
    sims = np.array([stat(rng.permutation(x)) for _ in range(permutations)])

    expected = -1.0 / (n - 1)
    # Two-sided pseudo p-value.
    extreme = np.sum(np.abs(sims - expected) >= abs(observed - expected))
    p = (extreme + 1) / (permutations + 1)
    z = (observed - sims.mean()) / sims.std(ddof=1)
    return MoranResult(float(observed), expected, float(p), float(z), permutations, threshold_km)


def idw_grid(
    gdf_m: gpd.GeoDataFrame,
    column: str,
    cell_m: float = 5000.0,
    power: float = 2.0,
    k: int = 12,
    pad_m: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse distance weighted surface from the k nearest samples.

    Returns (grid_x, grid_y, values) in the projected CRS of `gdf_m`.
    """
    data = gdf_m[[column, "geometry"]].dropna()
    xy = _coords(data)
    v = data[column].to_numpy(dtype=float)

    minx, miny, maxx, maxy = data.total_bounds
    gx = np.arange(minx - pad_m, maxx + pad_m + cell_m, cell_m)
    gy = np.arange(miny - pad_m, maxy + pad_m + cell_m, cell_m)
    mx, my = np.meshgrid(gx, gy)
    targets = np.column_stack([mx.ravel(), my.ravel()])

    k = min(k, len(v))
    d = np.sqrt(((targets[:, None, :] - xy[None, :, :]) ** 2).sum(axis=-1))
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    dk = np.take_along_axis(d, idx, axis=1)
    vk = v[idx]

    # A grid node sitting on a sample takes that sample's value exactly.
    w = 1.0 / np.maximum(dk, 1e-6) ** power
    est = (w * vk).sum(axis=1) / w.sum(axis=1)
    on_sample = dk.min(axis=1) < 1e-6
    if on_sample.any():
        rows = vk[on_sample]
        est[on_sample] = rows[np.arange(len(rows)), dk[on_sample].argmin(axis=1)]
    return mx, my, est.reshape(mx.shape)


def clip_to_boundary(gdf: gpd.GeoDataFrame, boundary_path: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Keep only samples inside a boundary file (any format geopandas reads)."""
    boundary = gpd.read_file(boundary_path).to_crs(gdf.crs)
    inside = gpd.sjoin(gdf, boundary[["geometry"]], how="inner", predicate="within")
    return inside.drop(columns="index_right"), boundary
