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
from scipy import ndimage as ndi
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


def nucleus_points(image: np.ndarray, labels: np.ndarray, pixel_size_um: float, input_scale: float,
                   prob_thresh: float = 0.2, model: str = "general", nuclei: list[int] | None = None,
                   pad_px: int = 16) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Spotiflow on each nucleus alone, with the contrast set by that nucleus (``normalize: nucleus``).

    Each nucleus is cut out with ``pad_px`` of margin, everything outside it is set to the
    nucleus median and the crop is scaled to its own 1-99.8 percentiles. Points outside their
    nucleus are dropped. Returns the same table as ``assign_nuclei`` (plus prob).
    """
    t0 = time.perf_counter()
    objs = ndi.find_objects(labels)
    ids = nuclei if nuclei is not None else [i + 1 for i, o in enumerate(objs) if o is not None]
    rows = []
    for nid in ids:
        if nid - 1 >= len(objs) or objs[nid - 1] is None:
            continue
        sy, sx = objs[nid - 1]
        y0, y1 = max(0, sy.start - pad_px), min(labels.shape[0], sy.stop + pad_px)
        x0, x1 = max(0, sx.start - pad_px), min(labels.shape[1], sx.stop + pad_px)
        mask = labels[y0:y1, x0:x1] == nid
        crop = image[y0:y1, x0:x1].astype(np.float32)
        crop[~mask] = float(np.median(crop[mask]))
        lo, hi = np.percentile(crop[mask], (1, 99.8))
        crop = (crop - lo) / max(float(hi - lo), 1e-6)
        pts, _ = spotiflow_points(crop, input_scale, prob_thresh=prob_thresh, model=model)
        iy = np.clip(np.round(pts["y_px"].to_numpy()).astype(int), 0, mask.shape[0] - 1)
        ix = np.clip(np.round(pts["x_px"].to_numpy()).astype(int), 0, mask.shape[1] - 1)
        pts = pts[mask[iy, ix]]
        rows.append(pd.DataFrame({"y_px": pts["y_px"].to_numpy() + y0, "x_px": pts["x_px"].to_numpy() + x0,
                                  "prob": pts["prob"].to_numpy(), "nucleus": nid}))
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["y_px", "x_px", "prob", "nucleus"])
    df["nucleus"] = df["nucleus"].astype(int)
    df["centroid_y_px"], df["centroid_x_px"] = df["y_px"], df["x_px"]
    df["centroid_y_um"], df["centroid_x_um"] = df["y_px"] * pixel_size_um, df["x_px"] * pixel_size_um
    info = {"normalize": "nucleus", "input_scale": input_scale, "prob_thresh": prob_thresh,
            "n_nuclei": len(ids), "runtime_s": round(time.perf_counter() - t0, 2), "n_points": len(df)}
    return df, info


def add_snr(points: pd.DataFrame, image: np.ndarray, labels: np.ndarray, half_px: int = 2) -> pd.DataFrame:
    """Add ``snr``: (peak in a small window - nucleus median) / nucleus noise SD (robust, MAD)."""
    out = points.copy()
    if not len(out):
        out["snr"] = pd.Series(dtype=float)
        return out
    img = image.astype(np.float32)
    ids = np.unique(out["nucleus"].to_numpy())
    stats = {}
    for nid in ids:
        v = img[labels == nid]
        med = float(np.median(v))
        stats[int(nid)] = (med, max(float(np.median(np.abs(v - med))) * 1.4826, 1e-6))
    peak = ndi.maximum_filter(img, size=2 * half_px + 1)
    iy = np.clip(np.round(out["y_px"].to_numpy()).astype(int), 0, img.shape[0] - 1)
    ix = np.clip(np.round(out["x_px"].to_numpy()).astype(int), 0, img.shape[1] - 1)
    med = np.array([stats[int(n)][0] for n in out["nucleus"]])
    sd = np.array([stats[int(n)][1] for n in out["nucleus"]])
    out["snr"] = (peak[iy, ix] - med) / sd
    return out
