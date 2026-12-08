"""Image I/O built on bioio (CZI, OME-TIFF, ...)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

PERCENTILES = (0.1, 1, 50, 99, 99.8, 99.9)


def _open(path: str | Path):
    from bioio import BioImage

    return BioImage(str(path))


def _pixel_sizes(img) -> dict[str, float | None]:
    pps = img.physical_pixel_sizes
    return {"Z": pps.Z, "Y": pps.Y, "X": pps.X}


def _base_metadata(img, path: str | Path) -> dict[str, Any]:
    dims = img.dims
    return {
        "path": str(path),
        "scene": img.current_scene,
        "dims_order": dims.order,
        "shape": {d: int(getattr(dims, d)) for d in dims.order},
        "channel_names": [str(c) for c in (img.channel_names or [])],
        "physical_pixel_sizes_um": _pixel_sizes(img),
        "dtype": str(img.dtype),
    }


def inspect_image(path: str | Path, scene: int = 0) -> dict[str, Any]:
    """Return a JSON-serialisable summary of an image file.

    Includes dims, channel names, physical pixel sizes (µm), dtype, scene count/names
    and per-channel min/max/percentiles (computed on T=0 of the selected scene).
    """
    img = _open(path)
    scenes = list(img.scenes)
    img.set_scene(scenes[scene])
    meta = _base_metadata(img, path)
    meta["scene_count"] = len(scenes)
    meta["scenes"] = [str(s) for s in scenes]

    data = img.get_image_data("CZYX", T=0)
    stats = []
    for ci in range(data.shape[0]):
        ch = data[ci]
        pct = np.percentile(ch, PERCENTILES)
        stats.append(
            {
                "index": ci,
                "name": meta["channel_names"][ci] if ci < len(meta["channel_names"]) else str(ci),
                "min": float(ch.min()),
                "max": float(ch.max()),
                "mean": float(ch.mean()),
                "percentiles": {str(p): float(v) for p, v in zip(PERCENTILES, pct)},
            }
        )
    meta["channel_stats"] = stats
    return meta


def load_image(path: str | Path, scene: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
    """Load T=0 of one scene as a CYX array (if Z == 1) or CZYX array, plus metadata."""
    img = _open(path)
    img.set_scene(img.scenes[scene])
    meta = _base_metadata(img, path)
    data = img.get_image_data("CZYX", T=0)
    if data.shape[1] == 1:
        data = data[:, 0]
        meta["array_axes"] = "CYX"
    else:
        meta["array_axes"] = "CZYX"
    return np.asarray(data), meta


def list_scenes(path: str | Path) -> list[str]:
    """Scene names of a file (most of our files have exactly one)."""
    return [str(s) for s in _open(path).scenes]


def read_header(path: str | Path, scene: int = 0) -> dict[str, Any]:
    """Metadata only (no pixel data): dims, channel names, pixel sizes, dtype."""
    img = _open(path)
    img.set_scene(img.scenes[scene])
    return _base_metadata(img, path)
