"""Z projection."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

MODES = ("mip", "best_focus")


def focus_scores(zyx: np.ndarray) -> np.ndarray:
    """Variance of the Laplacian per Z slice (higher = sharper)."""
    return np.array([ndi.laplace(s.astype(np.float32)).var() for s in zyx])


def project_z(
    stack: np.ndarray, mode: str = "mip", ref_channel: int = 0
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project a ZYX or CZYX stack along Z.

    mode "mip": maximum intensity projection.
    mode "best_focus": the single Z slice with the highest variance of Laplacian,
    chosen once per image on ``ref_channel`` (CZYX) and applied to all channels.
    Returns (projection, info) where info records the mode (and chosen slice).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if stack.ndim not in (3, 4):
        raise ValueError("expected ZYX or CZYX")
    z_axis = stack.ndim - 3
    info: dict[str, Any] = {"mode": mode, "n_z": int(stack.shape[z_axis])}
    if mode == "mip":
        return stack.max(axis=z_axis), info
    ref = stack if stack.ndim == 3 else stack[ref_channel]
    scores = focus_scores(ref)
    z = int(np.argmax(scores))
    info.update(best_z=z, focus_scores=[float(s) for s in scores], ref_channel=ref_channel)
    return np.take(stack, z, axis=z_axis), info
