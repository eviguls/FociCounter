"""Per-nucleus morphology and intensity features (all in µm / µm² / intensity units)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops_table

_PROPS = ("label", "area", "perimeter", "equivalent_diameter_area", "axis_major_length",
          "axis_minor_length", "eccentricity", "solidity", "extent", "orientation", "centroid",
          "intensity_mean", "intensity_std")


def order_labels(labels: np.ndarray) -> np.ndarray:
    """Relabel 1..N in reading order of centroids (top-to-bottom, then left-to-right).

    Makes nucleus IDs independent of the segmenter's internal numbering, so an ID on a QC
    overlay means the same nucleus in every table and re-run.
    """
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if not len(ids):
        return labels.astype(np.int32)
    cents = np.array(ndi.center_of_mass(np.ones_like(labels), labels, ids)).reshape(-1, 2)
    order = ids[np.lexsort((cents[:, 1], cents[:, 0]))]
    lut = np.zeros(int(labels.max()) + 1, np.int32)
    lut[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return lut[labels]


def nucleus_features(labels: np.ndarray, nuclear: np.ndarray, pixel_size_um: float,
                     nuclear_name: str = "dapi") -> pd.DataFrame:
    """One row per nucleus: shape descriptors + nuclear-stain intensity (cell-cycle proxy)."""
    px, px2 = pixel_size_um, pixel_size_um**2
    p = pd.DataFrame(regionprops_table(labels, intensity_image=nuclear.astype(np.float64), properties=_PROPS))
    n = nuclear_name.lower()
    df = pd.DataFrame({
        "nucleus": p["label"].astype(int),
        "centroid_y_um": p["centroid-0"] * px,
        "centroid_x_um": p["centroid-1"] * px,
        "area_um2": p["area"] * px2,
        "perimeter_um": p["perimeter"] * px,
        "equivalent_diameter_um": p["equivalent_diameter_area"] * px,
        "major_axis_um": p["axis_major_length"] * px,
        "minor_axis_um": p["axis_minor_length"] * px,
        "aspect_ratio": p["axis_major_length"] / p["axis_minor_length"].replace(0, np.nan),
        "eccentricity": p["eccentricity"],
        "circularity": 4 * np.pi * p["area"] / p["perimeter"].replace(0, np.nan) ** 2,
        "solidity": p["solidity"],
        "extent": p["extent"],
        "orientation_deg": np.degrees(p["orientation"]),
        f"{n}_mean": p["intensity_mean"],
        f"{n}_std": p["intensity_std"],
        f"{n}_cv": p["intensity_std"] / p["intensity_mean"].replace(0, np.nan),
        f"{n}_integrated": p["intensity_mean"] * p["area"],
    })
    return df


def channel_means(labels: np.ndarray, image: np.ndarray, name: str) -> pd.DataFrame:
    """Mean and integrated intensity of another channel per nucleus."""
    ids = np.arange(1, int(labels.max()) + 1)
    mean = ndi.mean(image.astype(np.float64), labels, ids) if len(ids) else []
    area = ndi.sum_labels(np.ones_like(labels), labels, ids) if len(ids) else []
    n = name.lower()
    return pd.DataFrame({"nucleus": ids, f"{n}_mean": mean, f"{n}_integrated": np.asarray(mean) * area})
