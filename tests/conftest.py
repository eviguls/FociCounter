"""Shared fixtures: a small synthetic experiment on disk (2 groups x 3 fields, OME-TIFF)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from skimage.measure import label

PX = 0.1  # µm / px


def fake_segmenter(img, diameter_px=None, gpu=False):
    """Stand-in for Cellpose: threshold + connected components."""
    return label(img > img.mean())


def synthetic_field(rng, n_foci: list[int], shape=(240, 720)) -> np.ndarray:
    """CYX uint16: DAPI discs (r=8 µm) + GFP Gaussian foci; ``n_foci[i]`` foci in nucleus i."""
    H, W = shape
    yy, xx = np.mgrid[:H, :W]
    dapi = rng.normal(100, 5, shape)
    gfp = rng.normal(200, 8, shape)
    for i, nf in enumerate(n_foci):
        cy, cx = H // 2, 120 + 240 * i
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= 80**2
        dapi[disc] += 900
        gfp[disc] += 100
        ang = np.linspace(0, 2 * np.pi, nf, endpoint=False) + rng.uniform(0, 1)
        for k, a in enumerate(ang):
            r = 25 + 20 * (k % 2)
            fy, fx = cy + r * np.sin(a), cx + r * np.cos(a)
            gfp += 400 * np.exp(-((yy - fy) ** 2 + (xx - fx) ** 2) / (2 * 2.5**2))
    return np.stack([dapi, gfp]).clip(0, 65535).astype(np.uint16)


def write_ome(path, data):
    tifffile.imwrite(path, data, ome=True, metadata={
        "axes": "CYX", "PhysicalSizeX": PX, "PhysicalSizeY": PX, "Channel": {"Name": ["DAPI", "GFP"]}})


@pytest.fixture
def experiment(tmp_path):
    """input/<group>/<field>.ome.tif and the true foci count of every nucleus (reading order)."""
    rng = np.random.default_rng(1)
    truth: dict[str, list[int]] = {}
    for group, base in (("WT", 2), ("KO", 6)):
        (tmp_path / "input" / group).mkdir(parents=True)
        for f in range(3):
            counts = [base + f, base + 2 * f, max(0, base - 2)]
            write_ome(tmp_path / "input" / group / f"img{f}.ome.tif", synthetic_field(rng, counts))
            truth[f"{group}__img{f}.ome"] = counts
    return tmp_path / "input", truth
