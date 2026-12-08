"""Spotiflow options normalize ("image" / "nucleus") and min_snr, and their calibration grid."""

from __future__ import annotations

import numpy as np
import pandas as pd

from focicounter import detect_spotiflow as dsf
from focicounter.calibration import candidates
from focicounter.config import Detector, Settings
from focicounter.foci import count_per_nucleus, filter_points, spotiflow_candidates


def _scene():
    labels = np.zeros((80, 80), np.int32)
    labels[5:35, 5:35] = 1
    labels[45:75, 45:75] = 2
    img = np.random.default_rng(0).normal(100, 5, labels.shape).astype(np.float32)
    img[labels == 2] += 900          # a much brighter nucleus
    img[20, 20] += 60                # faint focus in the dim nucleus (~12 SD)
    img[60, 60] += 400               # focus in the bright nucleus
    return img, labels


def test_add_snr_measures_peak_against_its_own_nucleus():
    img, labels = _scene()
    pts = pd.DataFrame({"y_px": [20.0, 60.0, 10.0], "x_px": [20.0, 60.0, 10.0], "nucleus": [1, 2, 1]})
    snr = dsf.add_snr(pts, img, labels)["snr"].to_numpy()
    assert snr[0] > 8 and snr[1] > 50 and snr[2] < 4
    assert len(dsf.add_snr(pts.iloc[:0], img, labels)) == 0


def test_filter_points_by_prob_and_snr():
    pts = pd.DataFrame({"prob": [0.9, 0.6, 0.9], "snr": [5.0, 5.0, 1.0], "nucleus": [1, 1, 1]})
    assert len(filter_points(pts, 0.5)) == 3
    assert len(filter_points(pts, 0.5, min_snr=2.0)) == 2
    assert len(filter_points(pts, 0.7, min_snr=2.0)) == 1
    det = Detector(method="spotiflow")
    det.spotiflow.prob_threshold, det.spotiflow.min_snr = 0.5, 2.0
    img, labels = _scene()
    assert count_per_nucleus(img, labels, 0.1, det, [1, 2], pts) == {1: 2, 2: 0}


def test_nucleus_mode_runs_each_nucleus_with_its_own_contrast(monkeypatch):
    img, labels = _scene()
    seen = []

    def fake_points(crop, scale, prob_thresh=0.2, model="general"):
        seen.append((crop.shape, float(np.percentile(crop, 50))))
        y, x = np.unravel_index(np.argmax(crop), crop.shape)  # the brightest pixel of the crop
        return pd.DataFrame({"y_px": [float(y), 0.0], "x_px": [float(x), 0.0], "prob": [0.9, 0.9]}), {}

    monkeypatch.setattr(dsf, "spotiflow_points", fake_points)
    det = Detector(method="spotiflow")
    det.spotiflow.normalize = "nucleus"
    pts, info = spotiflow_candidates(img, labels, 0.1, det, min_threshold=0.3)
    assert len(seen) == 2 and info["normalize"] == "nucleus"
    # each crop is scaled to its own nucleus (median near 0-1 whatever the nucleus brightness)
    assert all(0 <= med <= 1 for _, med in seen)
    # the corner point (outside the nucleus, in the padding) is dropped; the peaks map back
    got = {int(r.nucleus): (round(r.y_px), round(r.x_px)) for r in pts.itertuples()}
    assert got == {1: (20, 20), 2: (60, 60)} and "snr" in pts
    # only the requested nuclei are run (calibration fast path)
    seen.clear()
    pts, _ = spotiflow_candidates(img, labels, 0.1, det, min_threshold=0.3, nuclei=[2])
    assert len(seen) == 1 and set(pts["nucleus"]) == {2}


def test_default_grid_and_unchanged_fingerprint():
    s = Settings()
    cands = candidates(s.detector, s.calibration)
    sf = [d.spotiflow for d in cands if d.method == "spotiflow"]
    assert len(sf) == 5 * 2 * 2 and {d.normalize for d in sf} == {"image", "nucleus"}
    assert {d.min_snr for d in sf} == {None, 2.0}
    # analyses calibrated before these options existed keep their fingerprint
    s2 = s.model_copy(deep=True)
    s2.detector.spotiflow.normalize = "nucleus"
    assert s2.fingerprint({"detector"}) != s.fingerprint({"detector"})
    dump = s.model_dump(mode="json", include={"detector"})
    for k in ("normalize", "min_snr"):
        del dump["detector"]["spotiflow"][k]
    import hashlib
    import json

    old = hashlib.sha256(json.dumps(dump, sort_keys=True).encode()).hexdigest()[:12]
    assert s.fingerprint({"detector"}) == old
