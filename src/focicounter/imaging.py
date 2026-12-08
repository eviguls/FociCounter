"""Load one field of view as 2D planes (Z-projected if needed), named by channel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .analysis import FieldOfView
from .config import Settings, resolve_channel
from .io import load_image
from .preprocess import project_z


@dataclass
class FieldImage:
    planes: np.ndarray            # C, Y, X (projected)
    channel_names: list[str]
    pixel_size_um: float
    projection: dict[str, Any] = field(default_factory=dict)

    def channel(self, key: int | str) -> np.ndarray:
        return self.planes[resolve_channel(key, self.channel_names)]

    def name(self, key: int | str) -> str:
        i = resolve_channel(key, self.channel_names)
        return self.channel_names[i] if i < len(self.channel_names) else f"ch{i}"


def load_field(fov: FieldOfView, settings: Settings) -> FieldImage:
    arr, meta = load_image(fov.path, scene=fov.scene)
    names = meta["channel_names"] or [f"ch{i}" for i in range(arr.shape[0])]
    px = settings.pixel_size_um or fov.pixel_size_um
    if not px:
        raise ValueError(f"{fov.relpath}: pixel size unknown; set settings.pixel_size_um")
    if meta["array_axes"] == "CZYX":
        ref = settings.projection.ref_channel
        ref_c = resolve_channel(settings.channels.nuclear if ref is None else ref, names)
        planes, pinfo = project_z(arr, settings.projection.mode, ref_channel=ref_c)
    else:
        planes, pinfo = arr, {"mode": "none (single plane)", "n_z": 1}
    return FieldImage(np.asarray(planes), names, float(px), pinfo)
