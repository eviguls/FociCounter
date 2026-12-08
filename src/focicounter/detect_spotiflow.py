"""Spotiflow (pretrained) spot detection at reduced input scale, restricted to nuclei.

Spotiflow's pretrained models expect spots ~1-3 px across; DNA-repair foci at high
magnification are much larger (5-25 px at 0.055 µm/px), so the projection is downsampled by
``input_scale`` before prediction and coordinates are mapped back to full resolution.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from skimage.transform import resize

_MODELS: dict[str, Any] = {}


def _model(name: str = "general"):
    if name not in _MODELS:
        from spotiflow.model import Spotiflow

        _MODELS[name] = Spotiflow.from_pretrained(name, map_location="cpu")
    return _MODELS[name]


def default_threshold(name: str = "general") -> float:
    t = _model(name)._prob_thresh
    return float(t[0] if isinstance(t, (list, tuple)) else t)


def input_scale_for(pixel_size_um: float, target_pixel_um: float = 0.156) -> float:
    """Resize factor for Spotiflow: input_scale = min(1, pixel_size_um / target_pixel_um).

    The image is resampled to ~``target_pixel_um`` per pixel, where typical 53BP1/gH2AX foci
    (~0.4-0.8 µm across) are ~3-5 px wide, close to the spot sizes the pretrained model was
    trained on. 0.156 µm/px reproduces the empirically best scale 0.35 on New-10
    (0.0548 µm/px); images already coarser than the target are not upsampled (scale 1).
    """
    return float(min(1.0, pixel_size_um / target_pixel_um))


def spotiflow_points(image: np.ndarray, input_scale: float = 0.35, prob_thresh: float = 0.2,
                     model: str = "general", device: str = "cpu") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Predict spots on a 2D image after resizing by ``input_scale``.

    Returns (points table with full-resolution y_px, x_px and prob, info incl. runtime_s).
    """
    m = _model(model)
    H, W = image.shape
    t0 = time.perf_counter()
    if input_scale != 1:
        small = resize(image.astype(np.float32), (round(H * input_scale), round(W * input_scale)),
                       anti_aliasing=True, preserve_range=True)
    else:
        small = image.astype(np.float32)
    pts, details = m.predict(small, prob_thresh=prob_thresh, device=device, verbose=False)
    fy, fx = H / small.shape[0], W / small.shape[1]
    pts = np.asarray(pts, float).reshape(-1, 2)
    df = pd.DataFrame({"y_px": (pts[:, 0] + 0.5) * fy - 0.5, "x_px": (pts[:, 1] + 0.5) * fx - 0.5,
                       "prob": np.asarray(details.prob, float).ravel()})
    info = {"input_scale": input_scale, "small_shape": list(small.shape), "prob_thresh": prob_thresh,
            "runtime_s": round(time.perf_counter() - t0, 2), "n_points": len(df)}
    return df, info


def assign_nuclei(points: pd.DataFrame, labels: np.ndarray, pixel_size_um: float) -> pd.DataFrame:
    """Keep points inside a nucleus; add nucleus id and µm coordinates (centroid_* columns)."""
    iy = np.clip(np.round(points["y_px"].to_numpy()).astype(int), 0, labels.shape[0] - 1)
    ix = np.clip(np.round(points["x_px"].to_numpy()).astype(int), 0, labels.shape[1] - 1)
    nuc = labels[iy, ix]
    out = points.assign(nucleus=nuc)[nuc > 0].reset_index(drop=True)
    out["centroid_y_px"], out["centroid_x_px"] = out["y_px"], out["x_px"]
    out["centroid_y_um"] = out["y_px"] * pixel_size_um
    out["centroid_x_um"] = out["x_px"] * pixel_size_um
    return out
