from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from landdeg import classify, compute_index, load_method, pca_weights
from landdeg.stats import loss_contribution
from landdeg.synthetic import make_survey

METHOD = Path(__file__).resolve().parents[1] / "config" / "method.toml"


@pytest.fixture(scope="module")
def method():
    return load_method(METHOD)


@pytest.fixture(scope="module")
def survey():
    return make_survey(n=80, seed=7)


def test_method_weights_sum_to_one(method):
    assert sum(method.weights.values()) == pytest.approx(1.0)


def test_index_in_range_and_complementary(method, survey):
    out = compute_index(survey, method)
    assert out["sqi"].between(0, 1).all()
    assert np.allclose(out["sqi"] + out["degradation_index"], 1.0)
    assert out["degradation_class"].notna().all()


def test_ideal_and_worst_soils(method):
    best = {
        "organic_carbon": 3,
        "total_nitrogen": 0.3,
        "avail_p": 30,
        "cec": 20,
        "exch_k": 1,
        "base_saturation": 90,
        "ph_h2o": 6.5,
        "bulk_density": 1.1,
        "sand": 30,
        "slope": 1,
    }
    worst = {
        "organic_carbon": 0.1,
        "total_nitrogen": 0.01,
        "avail_p": 1,
        "cec": 1,
        "exch_k": 0.01,
        "base_saturation": 10,
        "ph_h2o": 4.0,
        "bulk_density": 1.9,
        "sand": 95,
        "slope": 30,
    }
    out = compute_index(pd.DataFrame([best, worst]), method)
    assert out["degradation_index"].tolist() == pytest.approx([0.0, 1.0])
    assert out["degradation_class"].tolist() == [method.class_labels[0], method.class_labels[-1]]


def test_missing_indicator_renormalises(method, survey):
    df = survey.head(3).copy()
    df.loc[0, "slope"] = np.nan
    out = compute_index(df, method)
    assert out.loc[0, "n_indicators"] == len(method.names) - 1
    assert 0 <= out.loc[0, "sqi"] <= 1


def test_missing_column_raises(method, survey):
    with pytest.raises(KeyError):
        compute_index(survey.drop(columns="cec"), method)


def test_class_edges(method):
    di = pd.Series([0.0, 0.2499, 0.25, 0.5, 0.75, 1.0])
    got = classify(di, method).tolist()
    labels = method.class_labels
    assert got == [labels[0], labels[0], labels[1], labels[2], labels[3], labels[3]]


def test_pca_weights_valid(method, survey):
    w = pca_weights(survey, method)
    assert set(w) == set(method.names)
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)
    assert all(v >= 0 for v in w.values())


def test_loss_contribution_sums_to_100(method, survey):
    out = compute_index(survey, method)
    c = loss_contribution(out, method)
    assert c["share_of_degradation_%"].sum() == pytest.approx(100, abs=0.05)
