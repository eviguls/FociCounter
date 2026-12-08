"""Inspect a microscopy image: metadata JSON + per-channel PNG previews.

Usage: python scripts/inspect_image.py IMAGE [--out DIR] [--scene N] [--no-previews]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from focicounter.io import inspect_image, load_image

COLORS = [(0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 0)]


def stretch(a: np.ndarray, lo: float = 0.5, hi: float = 99.8) -> np.ndarray:
    p0, p1 = np.percentile(a, (lo, hi))
    return np.clip((a.astype(np.float32) - p0) / max(p1 - p0, 1e-9), 0, 1)


def to_u8(a: np.ndarray) -> np.ndarray:
    return (a * 255).round().astype(np.uint8)


def write_previews(arr: np.ndarray, axes: str, names: list[str], out: Path) -> list[str]:
    from skimage.io import imsave

    proj = arr.max(axis=1) if axes == "CZYX" else arr  # C, Y, X
    _, H, W = proj.shape
    s = 512
    y0, x0 = max((H - s) // 2, 0), max((W - s) // 2, 0)
    written = []
    rgb = np.zeros((H, W, 3), np.float32)
    for ci in range(proj.shape[0]):
        name = names[ci] if ci < len(names) else f"ch{ci}"
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        st = stretch(proj[ci])
        f = out / f"c{ci}_{safe}_full.png"
        imsave(f, to_u8(st), check_contrast=False)
        written.append(str(f))
        f = out / f"c{ci}_{safe}_crop512.png"
        imsave(f, to_u8(st[y0 : y0 + s, x0 : x0 + s]), check_contrast=False)
        written.append(str(f))
        rgb += st[..., None] * np.array(COLORS[ci % len(COLORS)], np.float32)
    rgb = np.clip(rgb, 0, 1)
    for suffix, im in (("full", rgb), ("crop512", rgb[y0 : y0 + s, x0 : x0 + s])):
        f = out / f"composite_{suffix}.png"
        imsave(f, to_u8(im), check_contrast=False)
        written.append(str(f))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--out", default=None, help="output dir (default outputs/inspect_<stem>)")
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--no-previews", action="store_true")
    a = ap.parse_args()

    path = Path(a.image)
    out = Path(a.out) if a.out else Path("outputs") / f"inspect_{path.stem}"
    out.mkdir(parents=True, exist_ok=True)

    meta = inspect_image(path, scene=a.scene)
    if not a.no_previews:
        arr, m = load_image(path, scene=a.scene)
        meta["previews"] = write_previews(arr, m["array_axes"], meta["channel_names"], out)
        meta["preview_note"] = "max projection over Z if Z>1; 0.5-99.8 percentile stretch; crop = centre 512x512"
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "previews"}, indent=2))
    print(f"\nWrote {out / 'metadata.json'}")


if __name__ == "__main__":
    main()
