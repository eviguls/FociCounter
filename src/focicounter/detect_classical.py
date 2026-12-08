"""Per-nucleus, noise-normalised classical foci detector.

For each nucleus (crop padded by ``pad_um``; pixels outside the nucleus masked):

1. background = robust mode of sigma-clipped nuclear pixels
   (2.5*median - 1.5*mean, or the median if the distribution is crowded/skewed).
   noise sigma (``noise_estimator``):
     "mad"      - 1.4826 * MAD of the clipped pixels (includes texture / haze);
     "highpass" - 1.4826 * MAD of (I - Gaussian(I, highpass_sigma_px)) inside the nucleus,
                  rescaled so that it equals the raw sigma for white noise.
2. z = (I - bkg) / sigma  (noise units; 0 outside the nucleus).
3. multiscale scale-normalised LoG on z for focus radii [min_radius_um, max_radius_um]
   (sigma = r / sqrt(2)); candidates = local maxima over (all scales x spatial window
   of the smallest radius), positive response, inside the nucleus.
4. accept if z_peak >= k and h-dome prominence >= h (both evaluated as the maximum
   within one LoG sigma of the candidate).
5. foci masks: seeded watershed on -z, seeds = accepted peaks, mask = z >= c & nucleus.
   ``mask_mode`` "relative" additionally keeps, per focus, only the connected part
   around its peak with z >= max(c, mask_rel_fraction * peak_z) (FWHM-like at f=0.5).
   The reported ``prominence`` is uncapped: peak_z minus the key saddle to a higher
   accepted focus (watershed basin graph; saddle floored at 0 = background level).
6. per-nucleus summary incl. a pan-nuclear flag.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import reconstruction
from skimage.segmentation import watershed

DEFAULTS: dict[str, Any] = dict(
    pad_um=2.0, clip_sigma=3.0, clip_iters=5, crowded_skew=0.3,
    min_radius_um=0.15, max_radius_um=0.8, n_scales=6,
    k=4.0, h=2.0, c=2.0, pan_nuclear_fraction=0.5,
    noise_estimator="mad", highpass_sigma_px=2.0, mask_mode="abs", mask_rel_fraction=0.5,
)

FOCI_COLUMNS = ["focus", "centroid_y_px", "centroid_x_px", "peak_y", "peak_x", "area_um2",
                "peak_z", "prominence", "mask_threshold_z", "integrated_above_bkg", "scale_radius_um",
                "log_response"]


def robust_background(values: np.ndarray, clip_sigma: float = 3.0, clip_iters: int = 5,
                      crowded_skew: float = 0.3) -> tuple[float, float, dict[str, Any]]:
    """Sigma-clipped mode estimate and MAD noise of a 1D sample."""
    v = np.asarray(values, dtype=np.float64).ravel()
    for _ in range(clip_iters):
        med, std = np.median(v), v.std()
        keep = np.abs(v - med) <= clip_sigma * std
        if keep.all() or keep.sum() < 10:
            break
        v = v[keep]
    med, mean, std = float(np.median(v)), float(v.mean()), float(v.std())
    crowded = std > 0 and (mean - med) / std > crowded_skew
    bkg = med if crowded else 2.5 * med - 1.5 * mean
    sigma = 1.4826 * float(np.median(np.abs(v - med)))
    if sigma <= 0:
        sigma = std if std > 0 else 1.0
    return bkg, sigma, {"crowded": bool(crowded), "n_clipped_px": int(v.size)}


def highpass_noise(img: np.ndarray, mask: np.ndarray, sigma_px: float = 2.0) -> float:
    """Noise sigma from the MAD of the high-pass residual I - G_sigma * I inside ``mask``.

    Scaled by 1 / ||delta - g||_2 so that the estimate equals sigma for white noise; slow
    variations (texture, out-of-focus haze, gradients) are largely removed.
    """
    hp = img.astype(np.float64) - ndi.gaussian_filter(img.astype(np.float64), sigma_px)
    r = int(np.ceil(4 * sigma_px))
    delta = np.zeros((2 * r + 1, 2 * r + 1))
    delta[r, r] = 1.0
    gain = float(np.sqrt(((delta - ndi.gaussian_filter(delta, sigma_px, mode="constant")) ** 2).sum()))
    v = hp[mask]
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) / gain


def foci_prominences(z: np.ndarray, mask: np.ndarray, markers: np.ndarray, peak_z: np.ndarray) -> np.ndarray:
    """Uncapped prominence of each marked peak relative to the other marked peaks.

    Basins = seeded watershed of -z over the nucleus. The saddle between two adjacent basins
    is the highest min(z_a, z_b) over their shared boundary (8-connected). Peaks are merged in
    order of descending saddle (Kruskal); when two groups meet, the one with the lower top
    dies with prominence = its peak - saddle. Saddles are floored at 0 (background), so the
    highest peak (or an isolated one) gets its full height above background.
    """
    n = len(peak_z)
    prom = np.asarray(peak_z, float).copy()
    if n < 2:
        return prom
    ws = watershed(-z, markers, mask=mask)
    edges: dict[tuple[int, int], float] = {}
    H, W = ws.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sa = (slice(0, H - dy), slice(max(0, -dx), W - max(0, dx)))  # pixel
        sb = (slice(dy, H), slice(max(0, dx), W - max(0, -dx)))      # its (dy, dx) neighbour
        a, b, za, zb = ws[sa], ws[sb], z[sa], z[sb]
        sel = (a != b) & (a > 0) & (b > 0)
        if not sel.any():
            continue
        lo, hi = np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel])
        pas = np.minimum(za[sel], zb[sel])
        df = pd.DataFrame({"lo": lo, "hi": hi, "pas": pas}).groupby(["lo", "hi"])["pas"].max()
        for (i, j), v in df.items():
            k = (int(i), int(j))
            edges[k] = max(edges.get(k, -np.inf), float(v))
    parent = list(range(n + 1))
    top = [0.0] + list(np.asarray(peak_z, float))  # highest peak height in each group
    top_id = list(range(n + 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (i, j), v in sorted(edges.items(), key=lambda kv: -kv[1]):
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        lose, win = (ri, rj) if top[ri] < top[rj] else (rj, ri)
        prom[top_id[lose] - 1] = top[lose] - max(v, 0.0)
        parent[lose] = win
    return prom


def _disk_max(img: np.ndarray, y: int, x: int, r: float) -> tuple[float, int, int]:
    """Max of ``img`` within a disk of radius r around (y, x), and its position."""
    ri = max(1, int(np.ceil(r)))
    y0, y1 = max(0, y - ri), min(img.shape[0], y + ri + 1)
    x0, x1 = max(0, x - ri), min(img.shape[1], x + ri + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    win = np.where((yy - y) ** 2 + (xx - x) ** 2 <= max(r, 1.0) ** 2 + 1e-9, img[y0:y1, x0:x1], -np.inf)
    i = int(np.argmax(win))
    return float(win.flat[i]), int(yy.flat[i]), int(xx.flat[i])


def _relative_masks(z: np.ndarray, flabels: np.ndarray, accepted: list[dict[str, Any]],
                    c: float, f: float) -> np.ndarray:
    """Shrink each watershed region to its peak-connected part with z >= max(c, f * peak_z)."""
    out = np.zeros_like(flabels)
    for i, (a, sl) in enumerate(zip(accepted, ndi.find_objects(flabels, max_label=len(accepted))), 1):
        if sl is None:
            continue
        thr = max(c, f * a["peak_z"])
        a["mask_threshold_z"] = float(thr)
        keep = (flabels[sl] == i) & (z[sl] >= thr)
        cc, _ = ndi.label(keep)
        lab = cc[a["peak_y"] - sl[0].start, a["peak_x"] - sl[1].start]
        if lab:
            out[sl][cc == lab] = i
    return out


def detect_in_crop(img: np.ndarray, mask: np.ndarray, pixel_size_um: float, seeds_yx: np.ndarray | None = None,
                   **params: Any) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray]:
    """Detect foci in one nucleus crop. Returns (foci table, nucleus summary, foci labels).

    With ``seeds_yx`` (crop coordinates, e.g. Spotiflow points) the LoG candidate search and the
    k/h acceptance test are skipped: every seed is a focus. Its marker is snapped to the z maximum
    within the smallest focus radius, and the reported centroid is the seed position itself;
    masks, area and intensity come from the same watershed as in classical mode.
    """
    p = {**DEFAULTS, **params}
    img = img.astype(np.float64)
    bkg, sigma, binfo = robust_background(img[mask], p["clip_sigma"], p["clip_iters"], p["crowded_skew"])
    sigma_mad = sigma
    if p["noise_estimator"] == "highpass":
        sigma = highpass_noise(img, mask, p["highpass_sigma_px"]) or sigma_mad
    elif p["noise_estimator"] != "mad":
        raise ValueError(f"noise_estimator must be 'mad' or 'highpass', got {p['noise_estimator']!r}")
    z = np.where(mask, (img - bkg) / sigma, 0.0)

    radii_px = np.geomspace(p["min_radius_um"], p["max_radius_um"], int(p["n_scales"])) / pixel_size_um
    sigmas = radii_px / np.sqrt(2)
    if seeds_yx is not None:
        accepted = _seeded(z, mask, np.asarray(seeds_yx, float).reshape(-1, 2), max(1.0, radii_px[0]))
        return _finish(img, mask, z, bkg, sigma, sigma_mad, binfo, accepted, pixel_size_um, p, seeded=True)
    resp = np.stack([-(s**2) * ndi.gaussian_laplace(z, s) for s in sigmas])
    w = 2 * int(round(radii_px[0])) + 1
    maxf = ndi.maximum_filter(resp, size=(len(sigmas), w, w), mode="constant", cval=-np.inf)
    cand = (resp == maxf) & (resp > 0) & mask[None]
    si, yi, xi = np.nonzero(cand)
    order = np.argsort(-resp[si, yi, xi])

    dome = z - reconstruction(z - p["h"], z, method="dilation")
    accepted: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for j in order:
        s, y, x = int(si[j]), int(yi[j]), int(xi[j])
        zpk, py, px = _disk_max(z, y, x, sigmas[s])
        prom, _, _ = _disk_max(dome, y, x, sigmas[s])
        if zpk < p["k"] or prom < p["h"] - 1e-9 or (py, px) in seen or not mask[py, px]:
            continue
        seen.add((py, px))
        accepted.append(dict(peak_y=py, peak_x=px, scale_radius_um=float(radii_px[s] * pixel_size_um),
                             log_response=float(resp[s, y, x]), peak_z=zpk))
    return _finish(img, mask, z, bkg, sigma, sigma_mad, binfo, accepted, pixel_size_um, p)


def _seeded(z: np.ndarray, mask: np.ndarray, seeds: np.ndarray, r_snap: float) -> list[dict[str, Any]]:
    accepted, seen = [], set()
    H, W = z.shape
    for sy, sx in seeds:
        y, x = min(max(int(round(sy)), 0), H - 1), min(max(int(round(sx)), 0), W - 1)
        zpk, py, px = _disk_max(z, y, x, r_snap)
        if (py, px) in seen or not mask[py, px]:
            py, px, zpk = y, x, float(z[y, x])
        seen.add((py, px))
        accepted.append(dict(peak_y=py, peak_x=px, scale_radius_um=np.nan, log_response=np.nan, peak_z=zpk,
                             seed_y=float(sy), seed_x=float(sx)))
    return accepted


def _finish(img, mask, z, bkg, sigma, sigma_mad, binfo, accepted, pixel_size_um, p, seeded=False):
    markers = np.zeros(z.shape, np.int32)
    for i, a in enumerate(accepted, 1):
        markers[a["peak_y"], a["peak_x"]] = i
    fmask = (z >= p["c"]) & mask
    flabels = watershed(-z, markers, mask=fmask) if accepted else np.zeros(z.shape, np.int32)
    proms = foci_prominences(z, mask, markers, np.array([a["peak_z"] for a in accepted]))
    for a, pr in zip(accepted, proms):
        a["prominence"] = float(pr)
        a["mask_threshold_z"] = float(p["c"])
    if p["mask_mode"] == "relative" and accepted:
        flabels = _relative_masks(z, flabels, accepted, p["c"], p["mask_rel_fraction"])
    elif p["mask_mode"] not in ("abs", "relative"):
        raise ValueError(f"mask_mode must be 'abs' or 'relative', got {p['mask_mode']!r}")

    px_area = pixel_size_um**2
    rows = []
    if accepted:
        idx = np.arange(1, len(accepted) + 1)
        ones = np.ones_like(z)
        area = ndi.sum_labels(ones, flabels, idx)
        com = np.array(ndi.center_of_mass(ones, flabels, idx), dtype=float).reshape(-1, 2)
        integ = ndi.sum_labels(img - bkg, flabels, idx)
        for i, a in enumerate(accepted):
            a = dict(a)
            cy, cx = (a.pop("seed_y"), a.pop("seed_x")) if seeded else (com[i, 0], com[i, 1])
            if not np.isfinite(cy):  # empty mask (classical mode cannot hit this)
                cy, cx = a["peak_y"], a["peak_x"]
            rows.append(dict(focus=i + 1, centroid_y_px=cy, centroid_x_px=cx,
                             area_um2=float(area[i] * px_area), integrated_above_bkg=float(integ[i]), **a))
    foci = pd.DataFrame(rows, columns=FOCI_COLUMNS)

    n_mask = int(mask.sum())
    frac_c = float(fmask.sum() / max(n_mask, 1))
    summary = dict(n_foci=len(accepted), bkg=bkg, sigma=sigma, sigma_mad=sigma_mad,
                   noise_estimator=p["noise_estimator"], mask_mode=p["mask_mode"], crowded_bkg=binfo["crowded"],
                   foci_area_fraction=float((flabels > 0).sum() / max(n_mask, 1)),
                   integrated_foci_intensity=float(foci["integrated_above_bkg"].sum()) if rows else 0.0,
                   frac_above_c=frac_c, pan_nuclear=bool(frac_c > p["pan_nuclear_fraction"]))
    return foci, summary, flabels


def detect_foci(image: np.ndarray, labels: np.ndarray, pixel_size_um: float, seeds: pd.DataFrame | None = None,
                **params: Any) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Run the detector on every nucleus of a 2D image.

    ``seeds``: optional table with full-image ``y_px``, ``x_px`` and ``nucleus`` (e.g. Spotiflow
    points); if given, each seed is a focus (see detect_in_crop) and its row index is reported
    as ``seed_id``. Returns (foci table, per-nucleus table, full-image foci label image).
    Foci coordinates are in full-image pixels (and µm).
    """
    p = {**DEFAULTS, **params}
    pad = int(np.ceil(p["pad_um"] / pixel_size_um))
    foci_all, nuc_rows = [], []
    flab_full = np.zeros(labels.shape, np.int32)
    offset = 0
    for nid, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        y0, y1 = max(0, sl[0].start - pad), min(labels.shape[0], sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(labels.shape[1], sl[1].stop + pad)
        m = labels[y0:y1, x0:x1] == nid
        sd = None
        if seeds is not None:
            sd = seeds[seeds["nucleus"] == nid]
            seeds_yx = sd[["y_px", "x_px"]].to_numpy(float) - [y0, x0]
        else:
            seeds_yx = None
        foci, summ, flab = detect_in_crop(image[y0:y1, x0:x1], m, pixel_size_um, seeds_yx=seeds_yx, **p)
        nuc_rows.append({"nucleus": nid, **summ})
        if len(foci):
            foci = foci.assign(nucleus=nid)
            if sd is not None:
                foci["seed_id"] = sd.index.to_numpy()
            for col, off in (("centroid_y_px", y0), ("peak_y", y0), ("centroid_x_px", x0), ("peak_x", x0)):
                foci[col] = foci[col] + off
            foci_all.append(foci)
            sub = flab_full[y0:y1, x0:x1]
            sub[flab > 0] = flab[flab > 0] + offset
            offset += int(flab.max())
    foci_df = (pd.concat(foci_all, ignore_index=True) if foci_all
               else pd.DataFrame(columns=FOCI_COLUMNS + ["nucleus"]))
    foci_df.insert(0, "nucleus", foci_df.pop("nucleus"))
    foci_df["centroid_y_um"] = foci_df["centroid_y_px"].astype(float) * pixel_size_um
    foci_df["centroid_x_um"] = foci_df["centroid_x_px"].astype(float) * pixel_size_um
    return foci_df, pd.DataFrame(nuc_rows), flab_full
