"""Unit tests for the pure pieces: settings, sampling, agreement, calibration selection, morphology."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from focicounter.calibration import candidates, run_calibration, select
from focicounter.config import Calibration, Sampling, Settings, load_settings
from focicounter.metrics import agreement
from focicounter.morphology import nucleus_features, order_labels
from focicounter.sampling import draw_sample

# ---- settings -------------------------------------------------------------------------------------

def test_settings_reject_typos_and_bad_values():
    with pytest.raises(ValidationError):
        Settings.model_validate({"detector": {"classical": {"kk": 3}}})
    with pytest.raises(ValidationError):
        Settings.model_validate({"detector": {"method": "magic"}})
    with pytest.raises(ValidationError):
        Calibration.model_validate({"search": {"classical": {"not_a_param": [1]}}})
    with pytest.raises(ValidationError):
        Sampling(n_nuclei=4, min_fields=5)


def test_overrides_and_fingerprint():
    s = load_settings(None, ["detector.classical.k=2.5", "channels.foci=[RFP, GFP]"])
    assert s.detector.classical.k == 2.5 and s.channels.foci == ["RFP", "GFP"]
    base = Settings()
    assert s.fingerprint({"detector"}) != base.fingerprint({"detector"})
    assert s.fingerprint({"segmentation"}) == base.fingerprint({"segmentation"})


# ---- sampling -------------------------------------------------------------------------------------

def _nuclei(groups=("A", "B", "C"), fields_per_group=3, per_field=8) -> pd.DataFrame:
    rows = [dict(nucleus_uid=f"{g}{f}#{n}", field_id=f"{g}{f}", group=g, nucleus=n)
            for g in groups for f in range(fields_per_group) for n in range(1, per_field + 1)]
    return pd.DataFrame(rows)


def test_sample_rules_and_reproducibility():
    nuc = _nuclei()
    cfg = Sampling(n_nuclei=10, min_fields=5, min_per_group=2, seed=7)
    s1 = draw_sample(nuc, cfg)
    s2 = draw_sample(nuc.sample(frac=1, random_state=3), cfg)  # input order must not matter
    assert s1["nucleus_uid"].tolist() == s2["nucleus_uid"].tolist()
    assert len(s1) == 10 and s1["nucleus_uid"].is_unique
    assert s1["field_id"].nunique() >= 5
    assert s1["group"].value_counts().min() >= 2
    assert s1["order"].tolist() == list(range(1, 11))
    assert draw_sample(nuc, Sampling(n_nuclei=10, seed=8))["nucleus_uid"].tolist() != s1["nucleus_uid"].tolist()


def test_sample_with_few_fields_warns():
    with pytest.warns(UserWarning, match="fields available"):
        s = draw_sample(_nuclei(groups=("A",), fields_per_group=2), Sampling(n_nuclei=6, min_fields=5))
    assert len(s) == 6


# ---- agreement ------------------------------------------------------------------------------------

def test_agreement_penalises_bias_unlike_pearson():
    m = np.array([1, 4, 8, 12, 20])
    perfect = agreement(m, m)
    assert perfect["r2_identity"] == pytest.approx(1) and perfect["ccc"] == pytest.approx(1)
    doubled = agreement(m, 2 * m)
    assert doubled["pearson_r"] == pytest.approx(1)  # Pearson is blind to a 2x error ...
    assert doubled["r2_identity"] < 0.2 and doubled["ccc"] < 0.8  # ... these are not
    assert doubled["bias"] == pytest.approx(m.mean())


# ---- calibration ----------------------------------------------------------------------------------

def test_candidates_are_per_method_grids():
    s = Settings()
    cands = candidates(s.detector, s.calibration)
    assert len(cands) == 5 * 3 + 5 * 2 * 2  # classical k x h; spotiflow threshold x normalize x min_snr
    assert {c.method for c in cands} == {"classical", "spotiflow"}
    assert cands[0].classical.c == s.detector.classical.c  # untouched params come from the base


def test_select_tie_prefers_first_method_then_mae():
    scores = pd.DataFrame({"candidate": [0, 1, 2], "objective": [0.90, 0.91, 0.80], "mae": [1.0, 0.5, 0.1]})
    methods = pd.Series({0: "classical", 1: "spotiflow", 2: "classical"})
    assert select(scores, methods, ["classical", "spotiflow"], tolerance=0.02) == 0
    assert select(scores, methods, ["classical", "spotiflow"], tolerance=0.0) == 1


def test_run_calibration_finds_truth_and_cross_validates():
    rng = np.random.default_rng(0)
    manual = pd.Series(rng.integers(0, 30, 12), index=[f"u{i}" for i in range(12)])
    fields = pd.Series([f"f{i // 2}" for i in range(12)], index=manual.index)
    cal = Calibration(search={"classical": {"k": [2.0, 3.0, 4.0]}})
    cands = candidates(Settings().detector, cal)
    counts = pd.DataFrame({0: manual * 2, 1: manual + rng.integers(-1, 2, 12), 2: manual // 2})
    res = run_calibration(counts, manual, fields, cands, cal)
    assert res["winner"] == 1 and res["detector"].classical.k == 3.0
    assert res["cv"]["r2_identity"] > 0.9 and res["reliable"]
    assert len(res["oof"]) == 12 and set(res["table"].columns) >= {"method", "k", "r2_identity", "mae"}


# ---- morphology -----------------------------------------------------------------------------------

def test_order_labels_reading_order_and_features():
    lab = np.zeros((60, 60), np.int32)
    lab[40:50, 5:15] = 7    # bottom-left
    lab[5:15, 40:55] = 3    # top-right
    lab[5:15, 5:15] = 9     # top-left
    out = order_labels(lab)
    assert out[10, 10] == 1 and out[10, 45] == 2 and out[45, 10] == 3
    df = nucleus_features(out, np.where(out > 0, 100.0, 0.0), pixel_size_um=0.5)
    assert df["area_um2"].tolist() == pytest.approx([25.0, 37.5, 25.0])
    assert df["dapi_cv"].tolist() == pytest.approx([0, 0, 0])
    assert (df["solidity"] == 1).all()


def test_extend_sample_keeps_existing_and_balances_groups():
    from focicounter.sampling import extend_sample

    nuc = _nuclei()
    first = draw_sample(nuc, Sampling(n_nuclei=10, seed=0))
    more = extend_sample(nuc, first, 9, seed=0)
    assert len(more) == 9 and not set(more["nucleus_uid"]) & set(first["nucleus_uid"])
    assert more["order"].tolist() == list(range(11, 20))
    assert more["group"].value_counts().tolist() == [3, 3, 3]
    assert extend_sample(nuc, first, 9, seed=0)["nucleus_uid"].tolist() == more["nucleus_uid"].tolist()
