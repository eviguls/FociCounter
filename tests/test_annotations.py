import numpy as np
import pandas as pd
import pytest

from focicounter.annotations import (
    load_annotations,
    load_nucleus_annotation,
    pick_nuclei,
    save_nucleus_annotation,
    update_session,
)
from focicounter.metrics import evaluate_by_nucleus


def test_save_load_roundtrip(tmp_path):
    d = tmp_path / "img"
    save_nucleus_annotation(d, 3, np.array([[10, 20], [30.5, 40]]), ["proposal_kept", "added"], 0.1, "me")
    save_nucleus_annotation(d, 4, np.empty((0, 2)), [], 0.1, "me")  # annotated, no foci
    update_session(d, run_id="r1", nuclei_done=[3])
    update_session(d, nuclei_done=[4])
    df = load_nucleus_annotation(d, 3)
    assert list(df.columns) == ["y_px", "x_px", "y_um", "x_um", "source", "annotator", "timestamp"]
    assert df.y_um.tolist() == pytest.approx([1.0, 3.05]) and df.source.tolist() == ["proposal_kept", "added"]
    allann = load_annotations(d)
    assert allann.attrs["nuclei"] == [3, 4] and len(allann) == 2


def test_pick_nuclei_spans_and_clustered():
    nuclei = pd.DataFrame({"nucleus": range(1, 11), "n_foci": [5, 50, 10, 20, 30, 15, 25, 35, 40, 45]})
    rows = []
    for nid in range(1, 11):
        spacing = 0.5 if nid == 6 else 5.0  # nucleus 6 tightly clustered (µm)
        for k in range(4):
            rows.append(dict(nucleus=nid, centroid_y_px=k * spacing / 0.1, centroid_x_px=0.0))
    picks = pick_nuclei(nuclei, pd.DataFrame(rows), 0.1, n=5)
    assert len(picks) == 5 and len(set(picks)) == 5
    assert 1 in picks and 2 in picks  # lowest and highest n_foci
    assert picks[-1] == 6  # most clustered


def test_evaluate_by_nucleus_pooled():
    pred = pd.DataFrame(dict(nucleus=[1, 1, 1, 2, 9], centroid_y_um=[0, 5, 9, 0, 0], centroid_x_um=[0, 5, 9, 0, 0]))
    gt = pd.DataFrame(dict(nucleus=[1, 1, 2, 2], y_um=[0.3, 5, 0, 3], x_um=[0, 5.2, 0.1, 3]))
    res = evaluate_by_nucleus(pred, gt, [1, 2], 0.5).set_index("nucleus")
    assert res.loc["1", ["tp", "fp", "fn"]].tolist() == [2, 1, 0]
    assert res.loc["2", ["tp", "fp", "fn"]].tolist() == [1, 0, 1]
    pooled = res.loc["pooled"]
    assert (pooled.tp, pooled.fp, pooled.fn) == (3, 1, 1)  # nucleus 9 not annotated -> ignored
    assert pooled.precision == 0.75 and pooled.recall == 0.75
    assert pooled.count_error == 0 and pooled.abs_count_error == 1.0
