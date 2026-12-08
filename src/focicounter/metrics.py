"""Point-matching evaluation of foci detections."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def match_points(pred_yx: np.ndarray, gt_yx: np.ndarray, radius: float) -> dict[str, Any]:
    """One-to-one Hungarian matching of points within ``radius`` (same units as coords).

    Returns TP/FP/FN, precision, recall, F1 and the matched (pred, gt) index pairs.
    """
    pred = np.asarray(pred_yx, float).reshape(-1, 2)
    gt = np.asarray(gt_yx, float).reshape(-1, 2)
    pairs: list[tuple[int, int]] = []
    if len(pred) and len(gt):
        d = cdist(pred, gt)
        cost = np.where(d <= radius, d, 1e9)
        r, c = linear_sum_assignment(cost)
        pairs = [(int(i), int(j)) for i, j in zip(r, c) if d[i, j] <= radius]
    tp = len(pairs)
    fp, fn = len(pred) - tp, len(gt) - tp
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1, pairs=pairs)


def per_nucleus_count_error(pred_nucleus, gt_nucleus, nuclei=None) -> pd.DataFrame:
    """Per-nucleus predicted vs annotated counts and error (pred - gt)."""
    pred = pd.Series(np.asarray(pred_nucleus)).value_counts()
    gt = pd.Series(np.asarray(gt_nucleus)).value_counts()
    ids = np.union1d(pred.index, gt.index) if nuclei is None else np.asarray(nuclei)
    df = pd.DataFrame({"nucleus": ids})
    df["n_pred"] = df["nucleus"].map(pred).fillna(0).astype(int)
    df["n_gt"] = df["nucleus"].map(gt).fillna(0).astype(int)
    df["error"] = df["n_pred"] - df["n_gt"]
    return df


def evaluate_by_nucleus(pred: pd.DataFrame, gt: pd.DataFrame, nuclei: list[int], radius_um: float = 0.5,
                        pred_cols: tuple[str, str] = ("centroid_y_um", "centroid_x_um"),
                        gt_cols: tuple[str, str] = ("y_um", "x_um")) -> pd.DataFrame:
    """Match within each annotated nucleus; returns one row per nucleus plus a 'pooled' row.

    Columns: nucleus, n_pred, n_gt, tp, fp, fn, precision, recall, f1, count_error (pred - gt),
    abs_count_error. The pooled row sums TP/FP/FN and counts; its count_error is the sum and
    abs_count_error the mean absolute per-nucleus error.
    """
    rows = []
    for nid in nuclei:
        p = pred[pred["nucleus"] == nid][list(pred_cols)].to_numpy()
        g = gt[gt["nucleus"] == nid][list(gt_cols)].to_numpy()
        r = match_points(p, g, radius_um)
        rows.append(dict(nucleus=str(nid), n_pred=len(p), n_gt=len(g), tp=r["tp"], fp=r["fp"], fn=r["fn"],
                         precision=r["precision"], recall=r["recall"], f1=r["f1"],
                         count_error=len(p) - len(g), abs_count_error=abs(len(p) - len(g))))
    df = pd.DataFrame(rows, columns=["nucleus", "n_pred", "n_gt", "tp", "fp", "fn", "precision", "recall",
                                     "f1", "count_error", "abs_count_error"])
    tp, fp, fn = int(df.tp.sum()), int(df.fp.sum()), int(df.fn.sum())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    pooled = dict(nucleus="pooled", n_pred=int(df.n_pred.sum()), n_gt=int(df.n_gt.sum()), tp=tp, fp=fp, fn=fn,
                  precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                  count_error=int(df.count_error.sum()),
                  abs_count_error=float(df.abs_count_error.mean()) if len(df) else 0.0)
    return pd.concat([df, pd.DataFrame([pooled])], ignore_index=True)


def evaluate(pred: pd.DataFrame, gt: pd.DataFrame, radius_um: float = 0.5,
             cols: tuple[str, str] = ("centroid_y_um", "centroid_x_um")) -> dict[str, Any]:
    """Match predicted vs annotated foci (µm coordinates) and summarise per nucleus."""
    res = match_points(pred[list(cols)].to_numpy(), gt[list(cols)].to_numpy(), radius_um)
    if "nucleus" in pred and "nucleus" in gt:
        res["per_nucleus"] = per_nucleus_count_error(pred["nucleus"], gt["nucleus"])
    return res


def agreement(manual, auto) -> dict[str, float]:
    """Agreement between hand counts and automatic counts for the same nuclei.

    * ``r2_identity``: 1 - SS(auto - manual) / SS(manual - mean). R² about the line y = x, so
      unlike Pearson r² it also penalises bias and wrong slope (counting 2x everywhere gives r²=1
      but a poor r2_identity). 1 = perfect; can be negative.
    * ``ccc``: Lin's concordance correlation coefficient (same idea, bounded in [-1, 1]).
    * ``pearson_r``, ``mae``, ``bias`` (mean auto - manual), Bland-Altman 95 % limits of agreement.
    """
    m = np.asarray(manual, float)
    a = np.asarray(auto, float)
    if m.shape != a.shape or m.size == 0:
        raise ValueError("manual and auto must be non-empty and the same length")
    d = a - m
    ss_tot = float(((m - m.mean()) ** 2).sum())
    r2 = 1 - float((d**2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    vm, va = m.var(), a.var()
    cov = float(((m - m.mean()) * (a - a.mean())).mean())
    denom = vm + va + (m.mean() - a.mean()) ** 2
    ccc = 2 * cov / denom if denom > 0 else float("nan")
    r = cov / np.sqrt(vm * va) if vm > 0 and va > 0 else float("nan")
    sd = float(d.std(ddof=1)) if d.size > 1 else 0.0
    return dict(n=int(m.size), r2_identity=r2, ccc=float(ccc), pearson_r=float(r), mae=float(np.abs(d).mean()),
                bias=float(d.mean()), loa_low=float(d.mean() - 1.96 * sd), loa_high=float(d.mean() + 1.96 * sd))
