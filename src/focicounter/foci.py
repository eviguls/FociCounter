"""Foci detection front-end: one entry point for both detector methods.

* ``classical``: per-nucleus noise-normalised LoG detector (counts, masks, intensities).
* ``spotiflow``: pretrained Spotiflow gives the foci positions (= the count); masks, area and
  intensity come from the classical watershed seeded at those points (halo-proof relative masks).

Spotiflow runs once per image at the lowest probability threshold needed; ``filter_points``
then applies any higher threshold for free, which makes calibration cheap.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import Detector
from .detect_classical import detect_foci


def spotiflow_candidates(image: np.ndarray, labels: np.ndarray, px: float, det: Detector,
                         min_threshold: float | None = None,
                         nuclei: list[int] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Spotiflow points inside nuclei, with their probability (``prob``) and brightness (``snr``).

    ``det.spotiflow.normalize`` picks one run per image or one per nucleus (only ``nuclei`` if
    given, which keeps calibration fast).
    """
    from .detect_spotiflow import (
        add_snr,
        assign_nuclei,
        default_threshold,
        input_scale_for,
        nucleus_points,
        spotiflow_points,
    )

    cfg = det.spotiflow
    thr = min_threshold if min_threshold is not None else (
        cfg.prob_threshold if cfg.prob_threshold is not None else default_threshold(cfg.model))
    scale = input_scale_for(px, cfg.target_pixel_um)
    if cfg.normalize == "nucleus":
        pts, info = nucleus_points(image, labels, px, scale, prob_thresh=thr, model=cfg.model, nuclei=nuclei)
    else:
        raw, info = spotiflow_points(image, scale, prob_thresh=thr, model=cfg.model)
        pts = assign_nuclei(raw, labels, px)
        if nuclei is not None:
            pts = pts[pts["nucleus"].isin(nuclei)].reset_index(drop=True)
    return add_snr(pts, image, labels), info


def filter_points(points: pd.DataFrame, threshold: float, min_snr: float | None = None) -> pd.DataFrame:
    keep = points["prob"] >= threshold
    if min_snr is not None:
        keep &= points["snr"] >= min_snr
    return points[keep].reset_index(drop=True)


def detect(image: np.ndarray, labels: np.ndarray, px: float, det: Detector,
           points: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Detect foci in all nuclei of a 2D image.

    ``points``: precomputed Spotiflow candidates (method 'spotiflow' only), else computed here.
    Returns (foci table, per-nucleus summary, foci label image, info).
    """
    params = det.classical.model_dump()
    if det.method == "classical":
        foci, nsum, flab = detect_foci(image, labels, px, **params)
        return foci, nsum, flab, {"method": "classical"}

    from .detect_spotiflow import default_threshold

    info: dict[str, Any] = {"method": "spotiflow"}
    if points is None:
        points, info["spotiflow"] = spotiflow_candidates(image, labels, px, det)
    thr = det.spotiflow.prob_threshold
    thr = default_threshold(det.spotiflow.model) if thr is None else thr
    pts = filter_points(points, thr, det.spotiflow.min_snr)
    foci, nsum, flab = detect_foci(image, labels, px, seeds=pts, **{**params, "mask_mode": "relative"})
    if len(foci):
        foci["prob"] = pts.loc[foci["seed_id"].to_numpy(), "prob"].to_numpy()
    info["prob_threshold"] = thr
    return foci, nsum, flab, info


def count_per_nucleus(image: np.ndarray, labels: np.ndarray, px: float, det: Detector,
                      nuclei: list[int], points: pd.DataFrame | None = None) -> dict[int, int]:
    """Foci counts for selected nuclei only (fast path for calibration).

    Classical: runs the detector on the selected nuclei only. Spotiflow: counts the candidate
    points above the threshold (identical to the seeded detector's count).
    """
    if det.method == "spotiflow":
        assert points is not None, "pass precomputed spotiflow candidates"
        from .detect_spotiflow import default_threshold

        thr = det.spotiflow.prob_threshold
        thr = default_threshold(det.spotiflow.model) if thr is None else thr  # same rule as detect()
        vc = filter_points(points, thr, det.spotiflow.min_snr)["nucleus"].value_counts()
        return {n: int(vc.get(n, 0)) for n in nuclei}
    sub = np.where(np.isin(labels, nuclei), labels, 0)
    _, nsum, _ = detect_foci(image, sub, px, **det.classical.model_dump())
    got = dict(zip(nsum["nucleus"].astype(int), nsum["n_foci"].astype(int))) if len(nsum) else {}
    return {n: got.get(n, 0) for n in nuclei}
