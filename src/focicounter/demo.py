"""`focicounter demo`: a small synthetic experiment with KNOWN foci counts, for trying the workflow.

Two groups (``Control``, ``Irradiated``) x 3 fields, each a 2-channel OME-TIFF (``DAPI``, ``53BP1``)
at 0.1 µm/px with ~6-8 nuclei. Nuclei are textured ellipses; foci are Gaussian spots of varied
brightness (some faint, like real data) on a hazy nuclear background. Control nuclei carry few
foci (Poisson mean 3), irradiated nuclei many (mean 14).

The truth is written next to the images (``truth.csv``: one row per nucleus with its field,
group, centre in µm and true foci count; ``truth_summary.csv``: mean per group), so a user can
see how close the calibrated pipeline gets. Deterministic for a given seed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

PIXEL_UM = 0.1
SHAPE = (600, 600)
GROUPS = {"Control": 3.0, "Irradiated": 14.0}  # Poisson mean foci per nucleus
FIELDS_PER_GROUP = 3
CHANNELS = ["DAPI", "53BP1"]


def _place_nuclei(rng: np.random.Generator, n: int, shape: tuple[int, int]) -> list[tuple[float, ...]]:
    """Random non-overlapping ellipses (cy, cx, ry, rx, angle) fully inside the image."""
    H, W = shape
    out: list[tuple[float, ...]] = []
    for _ in range(400):
        if len(out) == n:
            break
        ry, rx = rng.uniform(42, 62), rng.uniform(42, 62)
        r = max(ry, rx)
        cy, cx = rng.uniform(r + 15, H - r - 15), rng.uniform(r + 15, W - r - 15)
        if all(np.hypot(cy - o[0], cx - o[1]) > r + max(o[2], o[3]) + 12 for o in out):
            out.append((cy, cx, ry, rx, rng.uniform(0, np.pi)))
    return out


def synthetic_field(rng: np.random.Generator, mean_foci: float, shape: tuple[int, int] = SHAPE,
                    n_nuclei: int = 7) -> tuple[np.ndarray, list[dict]]:
    """CYX uint16 image + one truth dict per nucleus."""
    H, W = shape
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    dapi = rng.normal(120, 6, shape).astype(np.float32)
    foci = rng.normal(180, 8, shape).astype(np.float32)
    truth = []
    for cy, cx, ry, rx, ang in _place_nuclei(rng, n_nuclei, shape):
        c, s = np.cos(ang), np.sin(ang)
        u, v = (yy - cy) * c + (xx - cx) * s, -(yy - cy) * s + (xx - cx) * c
        inside = (u / ry) ** 2 + (v / rx) ** 2 <= 1
        texture = rng.normal(0, 60, shape).astype(np.float32)
        dapi[inside] += rng.uniform(700, 1100) + texture[inside]
        foci[inside] += rng.uniform(60, 140) + 0.25 * texture[inside]  # haze + chromatin texture
        n = int(rng.poisson(mean_foci))
        placed: list[tuple[float, float]] = []
        for _ in range(200):
            if len(placed) == n:
                break
            rr, th = 0.8 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            fu, fv = rr * ry * np.cos(th), rr * rx * np.sin(th)
            fy, fx = cy + fu * c - fv * s, cx + fu * s + fv * c
            if all(np.hypot(fy - p[0], fx - p[1]) > 9 for p in placed):
                placed.append((fy, fx))
        for fy, fx in placed:
            amp = rng.choice([rng.uniform(120, 250), rng.uniform(300, 900)], p=[0.3, 0.7])  # some faint
            sig = rng.uniform(1.8, 3.0)
            y0, y1, x0, x1 = int(max(0, fy - 12)), int(min(H, fy + 13)), int(max(0, fx - 12)), int(min(W, fx + 13))
            foci[y0:y1, x0:x1] += amp * np.exp(-((yy[y0:y1, x0:x1] - fy) ** 2 + (xx[y0:y1, x0:x1] - fx) ** 2)
                                               / (2 * sig**2))
        truth.append({"centroid_y_um": round(cy * PIXEL_UM, 2), "centroid_x_um": round(cx * PIXEL_UM, 2),
                      "true_foci": len(placed)})
    # optics blur the scene (spatially correlated texture), then the camera adds pixel noise
    dapi = ndi.gaussian_filter(dapi, 2.0) + rng.normal(0, 4, shape)
    foci = ndi.gaussian_filter(foci, 1.2) + rng.normal(0, 4, shape)
    img = np.stack([dapi, foci]).clip(0, 65535).astype(np.uint16)
    return img, truth


def write_ome(path: Path, data: np.ndarray) -> None:
    import tifffile

    tifffile.imwrite(path, data, ome=True, compression="zlib", metadata={
        "axes": "CYX", "PhysicalSizeX": PIXEL_UM, "PhysicalSizeY": PIXEL_UM,
        "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm", "Channel": {"Name": CHANNELS}})


def make_demo(out_dir: str | Path, seed: int = 0) -> Path:
    """Write the demo experiment to ``out_dir`` (must not exist or be empty). Returns its path."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new folder for the demo images")
    rng = np.random.default_rng(seed)
    rows = []
    for group, mean in GROUPS.items():
        (out / group).mkdir(parents=True, exist_ok=True)
        for f in range(1, FIELDS_PER_GROUP + 1):
            name = f"{group.lower()}_{f:02d}.ome.tif"
            img, truth = synthetic_field(rng, mean)
            write_ome(out / group / name, img)
            rows += [{"group": group, "file": f"{group}/{name}", "nucleus_in_file": i, **t}
                     for i, t in enumerate(truth, 1)]
    truth = pd.DataFrame(rows)
    truth.to_csv(out / "truth.csv", index=False)
    truth.groupby("group")["true_foci"].agg(n_nuclei="size", mean="mean", median="median").round(2) \
        .reset_index().to_csv(out / "truth_summary.csv", index=False)
    (out / "README.txt").write_text(
        "FociCounter demo images (synthetic, made by `focicounter demo`).\n"
        "Two groups x 3 images, channels DAPI (nuclei) and 53BP1 (foci), 0.1 um per pixel.\n"
        "truth.csv holds the true number of foci in every nucleus; truth_summary.csv the group means.\n",
        encoding="utf-8")
    return out


# ---- using the truth: skip the hand counting, and check the results ---------------------------

def truth_per_nucleus(a) -> pd.Series:
    """True foci count of every segmented nucleus of a demo analysis (index: nucleus_uid).

    Nuclei are matched to the truth by centre (within 3 µm, same image). Raises ValueError for an
    analysis whose image folder has no demo ``truth.csv``, so real data can never be touched.
    """
    from .stages import NUCLEI_TABLE

    tf = Path(a.meta.input_dir) / "truth.csv"
    if not tf.exists():
        raise ValueError(f"{a.root} is not a demo analysis (its image folder has no truth.csv)")
    truth = pd.read_csv(tf)
    nuclei = pd.read_csv(a.path(*NUCLEI_TABLE))
    rel = {f.field_id: f.relpath for f in a.meta.fields}
    out: dict[str, int] = {}
    for _, n in nuclei.iterrows():
        t = truth[truth["file"] == rel.get(n["field_id"])]
        if len(t):
            d = np.hypot(t["centroid_y_um"] - n["centroid_y_um"], t["centroid_x_um"] - n["centroid_x_um"]).to_numpy()
            if d.min() <= 3:
                out[n["nucleus_uid"]] = int(t["true_foci"].iloc[int(d.argmin())])
    return pd.Series(out, name="true_foci", dtype=int)


def fill_true_counts(a) -> int:
    """Demo only: put the true count into every blank hand count (instead of clicking).

    Returns the number of nuclei filled; each is marked "demo: true count" in the note column.
    """
    from .stages import MANUAL_TABLE

    truth = truth_per_nucleus(a)
    a.require("sample")
    path = a.path(*MANUAL_TABLE)
    manual = pd.read_csv(path, dtype={"note": "object", "exclude": "object"})
    todo = manual["manual_count"].isna() & manual["nucleus_uid"].isin(truth.index)
    manual.loc[todo, "manual_count"] = manual.loc[todo, "nucleus_uid"].map(truth)
    manual.loc[todo, "note"] = "demo: true count"
    manual.to_csv(path, index=False)
    return int(todo.sum())


def check(a) -> dict:
    """How close the final counts are to the truth: per-nucleus agreement and the group means."""
    from .metrics import agreement

    a.require("count")
    truth = truth_per_nucleus(a)
    per = pd.read_csv(a.path("tables", "nuclei_foci.csv"))
    if "excluded" in per:
        per = per[~per["excluded"].astype(bool)]
    per = per[per["nucleus_uid"].isin(truth.index)]
    true = truth.reindex(per["nucleus_uid"]).to_numpy(float)
    res = agreement(true, per["n_foci"].to_numpy(float))
    res["groups"] = (per.assign(true=true).groupby("group")
                     .agg(n=("n_foci", "size"), true_mean=("true", "mean"), counted_mean=("n_foci", "mean"))
                     .round(1).to_dict(orient="index"))
    return res
