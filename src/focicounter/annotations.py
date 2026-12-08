"""Ground-truth point annotations: choosing nuclei, saving and loading per-nucleus CSVs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

COLUMNS = ["y_px", "x_px", "y_um", "x_um", "source", "annotator", "timestamp"]
SESSION_FILE = "annotation_session.json"


def nucleus_csv(ann_dir: str | Path, nucleus: int) -> Path:
    return Path(ann_dir) / f"nucleus_{int(nucleus)}.csv"


def clustered_score(foci: pd.DataFrame, pixel_size_um: float, radius_um: float = 1.0) -> pd.Series:
    """Per nucleus: fraction of foci whose nearest neighbour is closer than ``radius_um``."""
    out = {}
    for nid, f in foci.groupby("nucleus"):
        if len(f) < 2:
            out[nid] = 0.0
            continue
        pts = f[["centroid_y_px", "centroid_x_px"]].to_numpy() * pixel_size_um
        d, _ = cKDTree(pts).query(pts, k=2)
        out[nid] = float((d[:, 1] < radius_um).mean())
    return pd.Series(out, dtype=float)


def pick_nuclei(nuclei: pd.DataFrame, foci: pd.DataFrame, pixel_size_um: float, n: int = 5) -> list[int]:
    """Pick nuclei spanning low / median / high n_foci, plus the most clustered one."""
    srt = nuclei.drop_duplicates("nucleus").sort_values("n_foci")["nucleus"].astype(int).tolist()
    if len(srt) <= n:
        return srt
    picks: list[int] = []
    for q in (0.0, 0.5, 1.0, 0.75, 0.25):
        nid = srt[int(round(q * (len(srt) - 1)))]
        if nid not in picks:
            picks.append(nid)
        if len(picks) == n - 1:
            break
    score = clustered_score(foci, pixel_size_um).drop(labels=picks, errors="ignore")
    if len(score):
        picks.append(int(score.idxmax()))
    for nid in srt:  # top up if needed
        if len(picks) >= n:
            break
        if nid not in picks:
            picks.append(nid)
    return picks


def save_nucleus_annotation(ann_dir: str | Path, nucleus: int, yx_px: np.ndarray, sources: list[str],
                            pixel_size_um: float, annotator: str) -> Path:
    """Save full-image point coordinates for one nucleus."""
    ann_dir = Path(ann_dir)
    ann_dir.mkdir(parents=True, exist_ok=True)
    yx = np.asarray(yx_px, float).reshape(-1, 2)
    now = datetime.now().isoformat(timespec="seconds")
    df = pd.DataFrame({
        "y_px": yx[:, 0], "x_px": yx[:, 1],
        "y_um": yx[:, 0] * pixel_size_um, "x_um": yx[:, 1] * pixel_size_um,
        "source": list(sources), "annotator": annotator, "timestamp": now,
    }, columns=COLUMNS)
    path = nucleus_csv(ann_dir, nucleus)
    df.to_csv(path, index=False)
    return path


def load_nucleus_annotation(ann_dir: str | Path, nucleus: int) -> pd.DataFrame | None:
    path = nucleus_csv(ann_dir, nucleus)
    return pd.read_csv(path) if path.exists() else None


def update_session(ann_dir: str | Path, *, nuclei_done: list[int] = (), not_done: list[int] = (),
                   nuclei_empty: list[int] = (), not_empty: list[int] = (), **fields: Any) -> dict[str, Any]:
    """Merge fields into the session JSON.

    ``nuclei_done`` (nuclei that count as ground truth) and ``nuclei_empty`` (explicitly marked as
    having 0 foci) are accumulated as sorted sets; ``not_done`` / ``not_empty`` remove ids.
    """
    path = Path(ann_dir) / SESSION_FILE
    sess = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    done = (set(sess.get("nuclei_done", [])) | {int(n) for n in nuclei_done}) - {int(n) for n in not_done}
    empty = (set(sess.get("nuclei_empty", [])) | {int(n) for n in nuclei_empty}) - {int(n) for n in not_empty}
    sess.update(fields)
    sess["nuclei_done"] = sorted(done)
    sess["nuclei_empty"] = sorted(empty)
    sess["updated"] = datetime.now().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sess, indent=2), encoding="utf-8")
    return sess


def load_annotations(ann_dir: str | Path) -> pd.DataFrame:
    """All annotated points in a directory, with a ``nucleus`` column.

    Only nuclei listed as done in the session JSON (if present) are returned; ``attrs['nuclei']``
    lists them. A nucleus is done when it has >= 1 saved point or was explicitly marked empty
    ('e' in the annotator) -- a nucleus skipped with no points is NOT ground truth "0 foci".
    """
    ann_dir = Path(ann_dir)
    sess_path = ann_dir / SESSION_FILE
    if sess_path.exists():
        nuclei = json.loads(sess_path.read_text(encoding="utf-8")).get("nuclei_done", [])
    else:
        nuclei = sorted(int(p.stem.split("_")[1]) for p in ann_dir.glob("nucleus_*.csv"))
    frames = []
    for nid in nuclei:
        df = load_nucleus_annotation(ann_dir, nid)
        if df is not None:
            frames.append(df.assign(nucleus=int(nid)))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS + ["nucleus"])
    out.attrs["nuclei"] = [int(n) for n in nuclei if nucleus_csv(ann_dir, n).exists()]
    return out
