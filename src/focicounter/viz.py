"""QC overlays: full-field view and nucleus gallery."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402


def stretch(a: np.ndarray, lo: float = 0.5, hi: float = 99.8, ref: np.ndarray | None = None) -> np.ndarray:
    p0, p1 = np.percentile(a if ref is None else ref, (lo, hi))
    return np.clip((a.astype(np.float32) - p0) / max(p1 - p0, 1e-9), 0, 1)


def _rgb_with_outlines(gray: np.ndarray, labels: np.ndarray, foci_labels: np.ndarray | None = None) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[find_boundaries(labels, mode="inner")] = (0.2, 0.6, 1.0)
    if foci_labels is not None:
        rgb[find_boundaries(foci_labels, mode="inner")] = (1.0, 0.85, 0.0)
    return rgb


def overlay_full(img: np.ndarray, labels: np.ndarray, foci: pd.DataFrame, path: Path, title: str = "") -> None:
    """Full-field projection with nucleus outlines (blue), numbers, and foci centroids (red)."""
    H, W = img.shape
    dpi = 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(_rgb_with_outlines(stretch(img), labels), interpolation="nearest")
    if len(foci):
        ax.scatter(foci["centroid_x_px"], foci["centroid_y_px"], s=30, facecolors="none",
                   edgecolors="red", linewidths=1.0)
    for nid, (cy, cx) in enumerate(ndi.center_of_mass(labels > 0, labels, range(1, labels.max() + 1)), 1):
        ax.text(cx, cy, str(nid), color="cyan", fontsize=14, ha="center", va="center")
    if title:
        ax.text(10, 30, title, color="white", fontsize=16)
    ax.set_axis_off()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def gallery(img: np.ndarray, labels: np.ndarray, foci_labels: np.ndarray, foci: pd.DataFrame,
            nuclei: pd.DataFrame, path: Path, n: int = 12, pad: int = 20) -> list[int]:
    """Gallery of ``n`` nuclei spanning low to high n_foci: raw | overlay pairs.

    Overlay: nucleus outline (blue), watershed foci outlines (yellow), centroids (red).
    Returns the nucleus ids shown.
    """
    srt = nuclei.sort_values("n_foci").reset_index(drop=True)
    if len(srt) == 0:
        return []
    idx = np.unique(np.round(np.linspace(0, len(srt) - 1, min(n, len(srt)))).astype(int))
    ids = [int(srt.loc[i, "nucleus"]) for i in idx]
    ncols_pairs = 4
    nrows = int(np.ceil(len(ids) / ncols_pairs))
    fig, axes = plt.subplots(nrows, 2 * ncols_pairs, figsize=(4 * ncols_pairs * 2 * 0.75, 3.2 * nrows), squeeze=False)
    objs = ndi.find_objects(labels)
    for ax in axes.flat:
        ax.set_axis_off()
    for j, nid in enumerate(ids):
        sl = objs[nid - 1]
        y0, y1 = max(0, sl[0].start - pad), min(img.shape[0], sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(img.shape[1], sl[1].stop + pad)
        crop = img[y0:y1, x0:x1]
        m = labels[y0:y1, x0:x1] == nid
        g = stretch(crop, 0.5, 99.9, ref=crop[m])
        fl = np.where(m, foci_labels[y0:y1, x0:x1], 0)
        r, c = divmod(j, ncols_pairs)
        a_raw, a_ov = axes[r, 2 * c], axes[r, 2 * c + 1]
        a_raw.imshow(g, cmap="gray", interpolation="nearest")
        a_ov.imshow(_rgb_with_outlines(g, m.astype(int), fl), interpolation="nearest")
        f = foci[foci["nucleus"] == nid]
        a_ov.scatter(f["centroid_x_px"] - x0, f["centroid_y_px"] - y0, s=6, c="red")
        row = nuclei.set_index("nucleus").loc[nid]
        flag = " PAN" if row.get("pan_nuclear", False) else ""
        a_raw.set_title(f"nucleus {nid}", fontsize=9)
        a_ov.set_title(f"n_foci={int(row['n_foci'])}{flag}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return ids


def crop_nucleus(img: np.ndarray, labels: np.ndarray, nid: int, pad: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Crop around one nucleus: (image crop, boolean mask of that nucleus)."""
    sl = ndi.find_objects((labels == nid).astype(np.uint8))[0]
    y0, y1 = max(0, sl[0].start - pad), min(img.shape[0], sl[0].stop + pad)
    x0, x1 = max(0, sl[1].start - pad), min(img.shape[1], sl[1].stop + pad)
    return img[y0:y1, x0:x1], labels[y0:y1, x0:x1] == nid


def sample_gallery(crops: list[tuple[int, np.ndarray, np.ndarray]], path: Path, ncols: int = 4) -> None:
    """Blind gallery of the calibration sample: each panel titled only with its order number."""
    n = len(crops)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.6 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (order, crop, m) in zip(axes.flat, crops):
        ax.imshow(stretch(crop, 0.5, 99.9, ref=crop[m]), cmap="gray", interpolation="nearest")
        ax.contour(m, levels=[0.5], colors=["#4ea3ff"], linewidths=0.8)
        ax.set_title(f"#{order}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def agreement_plot(manual: np.ndarray, auto: np.ndarray, res: dict, path: Path) -> None:
    """Left: auto vs manual with the y = x line. Right: Bland-Altman (difference vs mean)."""
    m, a = np.asarray(manual, float), np.asarray(auto, float)
    ins = res["in_sample"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4))
    hi = max(m.max(), a.max(), 1) * 1.08
    ax1.plot([0, hi], [0, hi], color="0.6", lw=1, ls="--", label="y = x")
    ax1.scatter(m, a, s=28, color="#1f77b4", zorder=3)
    ax1.set(xlim=(0, hi), ylim=(0, hi), xlabel="hand count", ylabel="pipeline count", aspect="equal")
    cv = res.get("cv")
    cv_txt = f"\ncross-validated R²(y=x) {cv['r2_identity']:.2f}, MAE {cv['mae']:.1f}" if cv else ""
    ax1.set_title(f"R²(y=x) {ins['r2_identity']:.2f}, CCC {ins['ccc']:.2f}, MAE {ins['mae']:.1f}{cv_txt}",
                  fontsize=9)
    mean, diff = (m + a) / 2, a - m
    ax2.scatter(mean, diff, s=28, color="#1f77b4", zorder=3)
    for y, ls in ((ins["bias"], "-"), (ins["loa_low"], "--"), (ins["loa_high"], "--")):
        ax2.axhline(y, color="0.4", lw=1, ls=ls)
    ax2.axhline(0, color="0.8", lw=1)
    ax2.set(xlabel="mean of hand and pipeline", ylabel="pipeline - hand",
            title=f"Bland-Altman: bias {ins['bias']:+.1f}, 95% LoA [{ins['loa_low']:.1f}, {ins['loa_high']:.1f}]")
    ax2.title.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
