"""End-to-end run: read data -> check -> score -> spatial stats -> report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import plots, spatial, stats
from .config import Method, load_method
from .index import compute_index, pca_weights
from .validate import validate


@dataclass
class RunResult:
    table: pd.DataFrame
    report_path: Path
    out_dir: Path


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1 else f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def _md_table(df: pd.DataFrame) -> str:
    """Small markdown table writer (avoids the optional `tabulate` dependency)."""
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def _p(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"


def run(
    data_path: str | Path,
    method_path: str | Path,
    out_dir: str | Path,
    weights: str = "config",
    boundary: str | None = None,
    group: str = "land_use",
) -> RunResult:
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    method: Method = load_method(method_path)
    raw = read_table(data_path)

    checks = validate(raw, method.names)
    if not checks.ok:
        raise ValueError("data failed validation:\n- " + "\n- ".join(checks.errors))

    if weights == "pca":
        method = method.with_weights(pca_weights(raw, method))
    elif weights != "config":
        raise ValueError("weights must be 'config' or 'pca'")

    table = compute_index(raw, method)

    gdf = spatial.to_geodataframe(table)
    boundary_gdf = None
    if boundary:
        gdf, boundary_gdf = spatial.clip_to_boundary(gdf, boundary)
        table = table.loc[gdf.index]  # report only on samples inside the boundary
        if len(table) < 5:
            raise ValueError(f"only {len(table)} samples fall inside the boundary; need at least 5")
    gdf_m = spatial.project(gdf)

    moran = spatial.morans_i(gdf_m, "degradation_index")
    surface = spatial.idw_grid(gdf_m, "degradation_index")

    # Outputs
    table.to_csv(out / "scored_samples.csv", index=False)
    gdf.assign(degradation_class=gdf["degradation_class"].astype(str)).to_file(
        out / "scored_samples.gpkg", layer="samples", driver="GPKG"
    )

    dist = stats.class_distribution(table, method)
    contrib = stats.loss_contribution(table, method)
    labels = {i.name: i.label or i.name for i in method.indicators}

    plots.class_bar(dist, method, out / "figures" / "class_distribution.png")
    plots.sample_map(gdf_m, method, out / "figures" / "degradation_map.png", surface, boundary_gdf)
    plots.drivers(contrib, labels, out / "figures" / "drivers.png")
    has_group = group in table.columns
    if has_group:
        plots.by_land_use(table, out / "figures" / "by_land_use.png", group)

    # Report
    w = pd.Series(method.weights, name="weight").rename(labels).round(3).to_frame()
    desc = stats.descriptive(table, method.names).rename(index=labels)
    lines = [
        "# Land degradation hazard report",
        "",
        f"Data: `{Path(data_path).name}` ({len(table)} samples). Method: {method.name or Path(method_path).name}. "
        f"Weights: {'PCA-derived' if weights == 'pca' else 'from method file'}.",
        "",
        checks.to_markdown(),
        "## Degradation classes",
        "",
        _md_table(dist),
        "",
        f"Mean Degradation Index: {table['degradation_index'].mean():.3f} (SD {table['degradation_index'].std():.3f}).",
        "",
        "![classes](figures/class_distribution.png)",
        "",
        "## Spatial pattern",
        "",
        moran.describe(),
        "",
        "![map](figures/degradation_map.png)",
        "",
    ]
    if has_group:
        kw = stats.kruskal_by_group(table, group)
        lines += [f"## By {group.replace('_', ' ')}", "", _md_table(stats.by_group(table, group)), ""]
        if kw:
            verdict = "differ significantly" if kw[1] < 0.05 else "do not differ significantly"
            lines += [f"Kruskal-Wallis H = {kw[0]:.2f}, {_p(kw[1])}: groups {verdict} in Degradation Index.", ""]
        lines += ["![groups](figures/by_land_use.png)", ""]
    lines += [
        "## What drives degradation",
        "",
        "Each indicator's share of the total Degradation Index: weight x (1 - score), averaged over samples. "
        "The top rows are where soil management would recover the most quality.",
        "",
        _md_table(contrib.rename(index=labels).rename_axis("indicator")),
        "",
        "![drivers](figures/drivers.png)",
        "",
        "## Weights used",
        "",
        _md_table(w.rename_axis("indicator")),
        "",
        "## Descriptive statistics",
        "",
        _md_table(desc.rename_axis("indicator")),
        "",
    ]
    report = out / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return RunResult(table, report, out)
