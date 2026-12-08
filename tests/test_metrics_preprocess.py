import numpy as np
import pandas as pd

from focicounter.metrics import evaluate, match_points
from focicounter.preprocess import project_z


def test_match_points_hungarian():
    gt = np.array([[0, 0], [0, 0.9], [5, 5]])
    pred = np.array([[0, 0.44], [0, -0.2], [9, 9]])
    # greedy in pred order pairs pred0-gt0 and leaves pred1 unmatched; Hungarian gives 2 TP
    r = match_points(pred, gt, radius=0.5)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert abs(r["precision"] - 2 / 3) < 1e-9 and abs(r["recall"] - 2 / 3) < 1e-9


def test_match_points_empty():
    r = match_points(np.empty((0, 2)), np.array([[1, 1]]), 0.5)
    assert (r["tp"], r["fp"], r["fn"], r["recall"]) == (0, 0, 1, 0.0)


def test_evaluate_per_nucleus():
    pred = pd.DataFrame(dict(nucleus=[1, 1, 2], centroid_y_um=[0, 3, 10], centroid_x_um=[0, 3, 10]))
    gt = pd.DataFrame(dict(nucleus=[1, 2, 2], centroid_y_um=[0, 10, 20], centroid_x_um=[0.2, 10, 20]))
    r = evaluate(pred, gt, radius_um=0.5)
    assert r["tp"] == 2
    pn = r["per_nucleus"].set_index("nucleus")
    assert pn.loc[1, "error"] == 1 and pn.loc[2, "error"] == -1


def test_project_z():
    stack = np.zeros((2, 5, 32, 32), np.float32)
    rng = np.random.default_rng(0)
    stack[0, 3] = rng.normal(0, 10, (32, 32))  # sharpest slice of ref channel
    stack[1, 1, 5, 5] = 7
    mip, info = project_z(stack, "mip")
    assert mip.shape == (2, 32, 32) and info["mode"] == "mip" and mip[1, 5, 5] == 7
    bf, info = project_z(stack, "best_focus", ref_channel=0)
    assert info["best_z"] == 3 and bf.shape == (2, 32, 32)
    np.testing.assert_array_equal(bf, stack[:, 3])
