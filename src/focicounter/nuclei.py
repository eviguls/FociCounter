"""Nucleus segmentation with Cellpose on a downsampled DAPI projection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from skimage.segmentation import clear_border
from skimage.transform import resize

from .morphology import nucleus_features, order_labels

_MODEL = None


def _model(gpu: bool = False):
    global _MODEL
    if _MODEL is None:
        from cellpose import models

        _MODEL = models.CellposeModel(gpu=gpu)  # cellpose 4 default model (cpsam)
    return _MODEL


def run_cellpose(img: np.ndarray, diameter_px: float | None = None, gpu: bool = False) -> np.ndarray:
    masks, _flows, _styles = _model(gpu).eval(img, diameter=diameter_px)
    return np.asarray(masks)


def segment_nuclei(
    dapi: np.ndarray,
    pixel_size_um: float,
    target_pixel_um: float = 0.2,
    diameter_um: float | None = None,
    min_area_um2: float = 20,
    max_area_um2: float = 1000,
    drop_edge: bool = True,
    edge_margin_um: float = 1.0,
    gpu: bool = False,
    segmenter=run_cellpose,
    nuclear_name: str = "dapi",
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Segment nuclei in a 2D DAPI image.

    The image is downsampled to ~``target_pixel_um`` for Cellpose and the masks are
    upsampled back with nearest neighbour. Edge-touching nuclei (optional) and nuclei
    outside [min_area_um2, max_area_um2] are dropped; a nucleus counts as edge-touching when
    it comes within ``edge_margin_um`` of the border. Labels are renumbered 1..N in reading order
    (see morphology.order_labels). Returns (labels, morphology table, info).
    """
    scale = min(1.0, pixel_size_um / target_pixel_um)
    small_shape = tuple(max(1, round(s * scale)) for s in dapi.shape)
    small = resize(dapi.astype(np.float32), small_shape, anti_aliasing=scale < 1, preserve_range=True)
    eff_px = pixel_size_um / scale
    diameter_px = diameter_um / eff_px if diameter_um else None

    small_masks = segmenter(small, diameter_px=diameter_px, gpu=gpu)
    labels = resize(small_masks, dapi.shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
    n_raw = int(len(np.unique(labels)) - 1)

    if drop_edge:
        # Cellpose masks often stop a few pixels short of the image border (more so after
        # upsampling from the downsampled image), so "touching the border" is tested with a margin.
        labels = clear_border(labels, buffer_size=int(np.ceil(edge_margin_um / pixel_size_um)))
    px_area = pixel_size_um**2
    ids, counts = np.unique(labels, return_counts=True)
    areas = dict(zip(ids, counts * px_area))
    bad = [i for i in ids if i != 0 and not (min_area_um2 <= areas[i] <= max_area_um2)]
    if bad:
        labels[np.isin(labels, bad)] = 0
    labels = order_labels(labels)
    df = nucleus_features(labels, dapi, pixel_size_um, nuclear_name)
    info = {"downsample_scale": scale, "seg_pixel_um": eff_px, "small_shape": list(small_shape),
            "n_raw": n_raw, "n_kept": int(labels.max())}
    return labels, df, info
