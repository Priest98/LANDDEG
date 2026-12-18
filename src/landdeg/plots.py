"""Figures for the report (matplotlib only, no display needed)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Method

# Ordered from least to most degraded.
CLASS_COLOURS = ["#4d9221", "#d9c94a", "#e08a2c", "#b2182b", "#67001f"]

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
    }
)


def _colours(method: Method) -> dict[str, str]:
    return dict(zip(method.class_labels, CLASS_COLOURS, strict=False))


def class_bar(dist: pd.DataFrame, method: Method, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    colours = [_colours(method)[c] for c in dist.index]
    bars = ax.barh(dist.index, dist["percent"], color=colours)
    for bar, pct, n in zip(bars, dist["percent"], dist["samples"], strict=True):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}% (n={n})", va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Share of samples (%)")
    ax.set_xlim(0, max(100, dist["percent"].max() + 15))
    ax.set_title("Degradation class distribution")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sample_map(
    gdf_m: gpd.GeoDataFrame,
    method: Method,
    path: Path,
    surface: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    boundary: gpd.GeoDataFrame | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.8))
    if surface is not None:
        gx, gy, gv = surface
        mesh = ax.pcolormesh(gx, gy, gv, cmap="YlOrRd", vmin=0, vmax=1, shading="auto", alpha=0.85)
        fig.colorbar(mesh, ax=ax, shrink=0.75, fraction=0.04, pad=0.03, label="Degradation Index (IDW)")
    if boundary is not None:
        boundary.to_crs(gdf_m.crs).boundary.plot(ax=ax, color="black", linewidth=0.8)

    colours = _colours(method)
    for label in method.class_labels:
        sub = gdf_m[gdf_m["degradation_class"] == label]
        if len(sub):
            sub.plot(ax=ax, color=colours[label], edgecolor="black", linewidth=0.5, markersize=36, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7, frameon=False)
    ax.set_title("Sample sites by degradation class")
    ax.set_xlabel(f"Easting (m), {gdf_m.crs.name}")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(style="plain")
    ax.tick_params(axis="x", labelrotation=30)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def by_land_use(df: pd.DataFrame, path: Path, group: str = "land_use") -> None:
    order = df.groupby(group)["degradation_index"].median().sort_values().index
    data = [df.loc[df[group] == g, "degradation_index"].dropna() for g in order]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.boxplot(
        data,
        tick_labels=list(order),
        orientation="horizontal",
        widths=0.55,
        patch_artist=True,
        showfliers=False,  # every point is drawn below, so outliers would be doubled
        boxprops={"facecolor": "#f2e3c6"},
        medianprops={"color": "#8c2d04", "linewidth": 1.5},
    )
    for i, d in enumerate(data, start=1):
        ax.scatter(d, np.random.default_rng(i).normal(i, 0.06, len(d)), s=10, color="#444", alpha=0.6, zorder=3)
    ax.set_xlabel("Degradation Index (0 = best, 1 = worst)")
    ax.set_title(f"Degradation by {group.replace('_', ' ')}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def drivers(contrib: pd.DataFrame, labels: dict[str, str], path: Path) -> None:
    c = contrib.sort_values("share_of_degradation_%")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.barh([labels.get(n, n) for n in c.index], c["share_of_degradation_%"], color="#b35806")
    for bar, v in zip(bars, c["share_of_degradation_%"], strict=True):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Share of total degradation (%)")
    ax.set_title("Where the lost soil quality comes from")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
