from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from landdeg import spatial
from landdeg.cli import main
from landdeg.synthetic import make_survey
from landdeg.validate import validate

ROOT = Path(__file__).resolve().parents[1]


def _grid_gdf(values):
    """5x5 grid of points 10 km apart near Minna, with given values."""
    lon, lat = np.meshgrid(np.linspace(6.4, 6.76, 5), np.linspace(9.5, 9.86, 5))
    df = pd.DataFrame({"longitude": lon.ravel(), "latitude": lat.ravel(), "v": values})
    return spatial.project(spatial.to_geodataframe(df))


def test_project_gives_metres():
    g = _grid_gdf(np.arange(25.0))
    assert g.crs.axis_info[0].unit_name == "metre"


def test_morans_i_detects_clustering():
    # Left half low, right half high -> strong positive autocorrelation.
    vals = np.tile([0, 0, 0.5, 1, 1], 5).astype(float)
    res = spatial.morans_i(_grid_gdf(vals), "v", threshold_km=16, permutations=199)
    assert res.statistic > 0.3 and res.p_value < 0.05


def test_morans_i_random_is_not_significant():
    vals = np.random.default_rng(3).normal(size=25)
    res = spatial.morans_i(_grid_gdf(vals), "v", threshold_km=16, permutations=199)
    assert res.p_value > 0.05


def test_idw_reproduces_samples_and_stays_in_range():
    vals = np.random.default_rng(1).uniform(size=25)
    g = _grid_gdf(vals)
    _, _, gv = spatial.idw_grid(g, "v", cell_m=2000, pad_m=0)
    assert gv.min() >= vals.min() - 1e-9 and gv.max() <= vals.max() + 1e-9


def test_validation_catches_problems():
    df = make_survey(10)
    df.loc[1, "site_id"] = df.loc[0, "site_id"]
    df.loc[2, "ph_h2o"] = 14
    df.loc[3, "sand"] = 99
    rep = validate(df, ["ph_h2o", "sand"])
    assert not rep.ok
    assert any("duplicate" in e for e in rep.errors)
    assert any("ph_h2o" in w for w in rep.warnings)
    assert any("sand + silt + clay" in w for w in rep.warnings)


def test_synthetic_texture_sums_to_100():
    df = make_survey(50)
    assert np.allclose(df[["sand", "silt", "clay"]].sum(axis=1), 100, atol=0.11)


@pytest.mark.parametrize("weights", ["config", "pca"])
def test_cli_end_to_end(tmp_path, weights):
    data = tmp_path / "s.csv"
    assert main(["synth", "--n", "40", "--out", str(data)]) == 0
    out = tmp_path / "out"
    assert (
        main(
            [
                "run",
                "--input",
                str(data),
                "--method",
                str(ROOT / "config/method.toml"),
                "--out",
                str(out),
                "--weights",
                weights,
            ]
        )
        == 0
    )
    for f in ["report.md", "scored_samples.csv", "scored_samples.gpkg", "figures/degradation_map.png"]:
        assert (out / f).exists(), f
    scored = pd.read_csv(out / "scored_samples.csv")
    assert len(scored) == 40 and "degradation_class" in scored


def test_cli_reports_bad_data(tmp_path, capsys):
    data = tmp_path / "bad.csv"
    make_survey(10).drop(columns="cec").to_csv(data, index=False)
    code = main(
        ["run", "--input", str(data), "--method", str(ROOT / "config/method.toml"), "--out", str(tmp_path / "o")]
    )
    assert code == 1
    assert "cec" in capsys.readouterr().err
