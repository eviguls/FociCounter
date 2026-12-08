"""napari point annotator: one nucleus at a time, click each focus.

``Annotator`` is the single-image ground-truth tool for detector benchmarking (point-level F1 via
``scripts/evaluate.py``); it reads old ``outputs/<run>`` folders. The workflow's hand-counting
window for the calibration sample is ``counting.CountingWindow``.

Keys: 2 add | 3 select (Delete removes) | 4 pan/zoom | n / p next / previous (autosave) |
s save | g gamma | c contrast | e mark the nucleus as truly 0 foci.
"""

from __future__ import annotations

import getpass
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

PROPOSAL, ADDED = "proposal_kept", "added"
COLORS = {PROPOSAL: "magenta", ADDED: "cyan"}
GAMMAS = (1.0, 0.7, 0.5, 1.5)
CONTRAST_HI = (99.9, 99.5, 99.99, 100.0)

HOWTO = """\
FociCounter annotator: one nucleus at a time. Click every focus (cyan); magenta = detector proposal.
  2 = add mode (click to add a focus) | 3 = select mode (click/drag, then Delete removes)
  n / p = next / previous nucleus (autosaves) | s = save now | 4 = pan/zoom (scroll to zoom)
  g = cycle gamma (1, 0.7, 0.5, 1.5) | c = cycle contrast max (99.9, 99.5, 99.99, 100 %ile)
  e = mark this nucleus as truly 0 foci (an empty nucleus you skip is NOT counted). Saved to {out}."""


@dataclass
class Crop:
    """What the viewer shows for one nucleus. Coordinates in the crop; ``offset`` maps to the image."""

    title: str
    foci: np.ndarray
    nuclear: np.ndarray
    mask: np.ndarray
    offset: tuple[int, int]
    points: np.ndarray        # (n, 2) points to start from (saved or proposals), crop coordinates
    sources: list[str]
    resumed: bool


class _PointAnnotator:
    """Shared napari viewer logic. Subclasses implement ``n_items``, ``crop``, ``persist``."""

    channel_name = "foci"

    def __init__(self, show: bool = True, title: str = "FociCounter annotator"):
        import napari

        self.i = 0
        self.gamma_i = 0
        self.contrast_i = 0
        self.points = None
        self.empty: set[Any] = set()
        self.viewer = napari.Viewer(title=title, show=show)
        for key, fn in self._keys().items():
            self.viewer.bind_key(key, fn, overwrite=True)
        self.load(0)

    # ---- subclass API ------------------------------------------------------------------------
    @property
    def n_items(self) -> int:
        raise NotImplementedError

    def crop(self, i: int) -> Crop:
        raise NotImplementedError

    def persist(self, i: int, yx_full: np.ndarray, sources: list[str], status: str) -> Path:
        """Save item ``i``; status is 'points', 'empty' (marked 0 foci) or 'skipped'."""
        raise NotImplementedError

    def item_key(self, i: int) -> Any:
        return i

    # ---- viewer --------------------------------------------------------------------------------
    def _keys(self) -> dict[str, Any]:
        return {"n": lambda *_: self.step(1), "p": lambda *_: self.step(-1), "s": lambda *_: self.save(),
                "g": lambda *_: self.cycle_gamma(), "c": lambda *_: self.cycle_contrast(),
                "e": lambda *_: self.mark_empty()}

    def _limits(self, img: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
        vals = img[mask] if mask.any() else img.ravel()
        lo, hi = np.percentile(vals, (0.5, CONTRAST_HI[self.contrast_i]))
        return float(lo), float(max(hi, lo + 1))

    def _recolor(self, *_):
        pts = self.points
        if pts is None or not len(pts.data):
            return
        pts.face_color = [COLORS.get(s, "yellow") for s in pts.features["source"].astype(str)]
        pts.refresh()

    def _on_data(self, event) -> None:
        # napari copies the selected point's features into new points; mark new ones as added
        action = str(getattr(event, "action", ""))
        if action.endswith("added"):
            idx = list(getattr(event, "data_indices", ()) or [])
            if idx:
                feats = self.points.features.copy()
                n = len(feats)
                feats.iloc[[i % n for i in idx], feats.columns.get_loc("source")] = ADDED
                self.points.features = feats
        if action.endswith(("added", "removed")):
            self._recolor()

    def load(self, i: int) -> None:
        self.i = i
        c = self.cur = self.crop(i)
        self.box = (c.offset[0], c.offset[0] + c.mask.shape[0], c.offset[1], c.offset[1] + c.mask.shape[1])
        v = self.viewer
        v.layers.clear()
        v.add_image(c.nuclear, name="nuclear", colormap="blue", blending="additive", visible=False,
                    contrast_limits=self._limits(c.nuclear, c.mask))
        self.img_layer = v.add_image(c.foci, name=self.channel_name, colormap="gray",
                                     contrast_limits=self._limits(c.foci, c.mask), gamma=GAMMAS[self.gamma_i])
        outline = v.add_labels(c.mask.astype(np.uint8), name="nucleus outline", opacity=0.6)
        outline.contour = max(1, int(round(0.1 / self.px)))
        self.points = v.add_points(
            c.points.reshape(-1, 2), name="foci", size=max(4.0, 0.5 / self.px), symbol="ring", border_width=0,
            features=pd.DataFrame({"source": pd.Categorical(c.sources, categories=[PROPOSAL, ADDED])}),
            face_color=COLORS[ADDED],
        )
        self.points.feature_defaults = {"source": ADDED}
        self.points.current_face_color = COLORS[ADDED]
        self._recolor()
        self.points.events.data.connect(self._on_data)
        for key, fn in self._keys().items():
            self.points.bind_key(key, fn, overwrite=True)
        v.layers.selection.active = self.points
        self.points.mode = "add"
        v.reset_view()
        state = "resumed" if c.resumed else "start"
        v.title = f"{c.title} ({self.i + 1}/{self.n_items}) | {len(c.points)} points | {state}"
        print(f"{c.title} ({self.i + 1}/{self.n_items}): {len(c.points)} points ({state})")

    def current_points(self) -> tuple[np.ndarray, list[str]]:
        yx = np.asarray(self.points.data, float).reshape(-1, 2) + list(self.cur.offset)
        src = self.points.features["source"].astype(str).tolist() if len(yx) else []
        return yx, src

    def save(self) -> Path:
        """Save the current nucleus. It counts only if it has points or is marked empty."""
        yx, src = self.current_points()
        key = self.item_key(self.i)
        if len(yx):
            self.empty.discard(key)
            status = "points"
        else:
            status = "empty" if key in self.empty else "skipped"
        path = self.persist(self.i, yx, src, status)
        msg = {"points": f"saved {len(yx)} points", "empty": "saved as EMPTY (0 foci)",
               "skipped": "no points -> not counted (press e if it truly has 0 foci)"}[status]
        print(f"{self.cur.title}: {msg}")
        return path

    def mark_empty(self) -> None:
        if len(self.points.data):
            print(f"{self.cur.title} still has {len(self.points.data)} points; delete them first, then press e")
            return
        self.empty.add(self.item_key(self.i))
        self.save()

    def step(self, d: int) -> None:
        self.save()
        self.load((self.i + d) % self.n_items)

    def cycle_gamma(self) -> None:
        self.gamma_i = (self.gamma_i + 1) % len(GAMMAS)
        self.img_layer.gamma = GAMMAS[self.gamma_i]

    def cycle_contrast(self) -> None:
        self.contrast_i = (self.contrast_i + 1) % len(CONTRAST_HI)
        self.img_layer.contrast_limits = self._limits(self.cur.foci, self.cur.mask)


# ---- legacy single-image ground truth (benchmarking) ---------------------------------------------

class Annotator(_PointAnnotator):
    """Point ground truth for one image from an old ``outputs/<run>`` folder (detector benchmarking)."""

    def __init__(self, image: str | Path, run_dir: str | Path, nuclei: list[int] | None = None,
                 channel: str | int | None = None, annotator: str | None = None,
                 out_root: str | Path = "data/annotations", pad_um: float = 2.0, show: bool = True,
                 proposals: bool = True, name: str | None = None):
        from .annotations import pick_nuclei, update_session
        from .config import load_config, resolve_channel
        from .io import load_image
        from .preprocess import project_z

        self.image = Path(image)
        self.run_dir = Path(run_dir)
        cfg = load_config(self.run_dir / "config_used.yaml")
        arr, meta = load_image(self.image, scene=cfg.get("scene", 0))
        self.px = float(cfg.get("pixel_size_um") or meta["physical_pixel_sizes_um"]["X"])
        names = meta["channel_names"]
        self.nuc_c = resolve_channel(cfg["nuclear_channel"], names)
        if meta["array_axes"] == "CZYX":
            pcfg = cfg.get("projection", {}) or {}
            ref = pcfg.get("ref_channel")
            self.proj, self.pinfo = project_z(arr, pcfg.get("mode", "mip"),
                                              ref_channel=self.nuc_c if ref is None else resolve_channel(ref, names))
        else:
            self.proj, self.pinfo = arr, {"mode": "none (2D)"}
        ch = channel if channel is not None else cfg["foci_channels"][0]
        self.foci_c = resolve_channel(ch, names)
        self.channel_name = names[self.foci_c] if self.foci_c < len(names) else str(self.foci_c)

        self.labels = np.load(self.run_dir / "nuclei_labels.npy")
        foci = pd.read_csv(self.run_dir / "foci.csv")
        if "channel" in foci:
            foci = foci[foci["channel"].astype(str) == self.channel_name]
        self.foci = foci
        nuc = pd.read_csv(self.run_dir / "nuclei.csv")
        if "channel" in nuc:
            nuc = nuc[nuc["channel"].astype(str) == self.channel_name]
        self.ids = [int(n) for n in nuclei] if nuclei else pick_nuclei(nuc, foci, self.px)
        self.objs = ndi.find_objects(self.labels)
        self.pad = int(np.ceil(pad_um / self.px))
        self.proposals = proposals
        self.out = Path(out_root) / (name or (self.image.stem if proposals else f"{self.image.stem}_blind"))
        self.user = annotator or getpass.getuser()
        sess_path = self.out / "annotation_session.json"
        empty = set(json.loads(sess_path.read_text(encoding="utf-8")).get("nuclei_empty", [])) \
            if sess_path.exists() else set()
        update_session(self.out, image=str(self.image), run_id=self.run_dir.name, run_dir=str(self.run_dir),
                       channel=self.channel_name, pixel_size_um=self.px, projection=self.pinfo.get("mode"),
                       nuclei_selected=self.ids, proposals_shown=self.proposals)
        super().__init__(show=show, title=f"FociCounter annotator - {self.image.name}")
        self.empty |= empty

    @property
    def n_items(self) -> int:
        return len(self.ids)

    @property
    def nucleus(self) -> int:
        return self.ids[self.i]

    def item_key(self, i: int) -> int:
        return self.ids[i]

    def crop(self, i: int) -> Crop:
        from .annotations import load_nucleus_annotation

        nid = self.ids[i]
        sl = self.objs[nid - 1]
        if sl is None:
            raise ValueError(f"nucleus {nid} not in label image")
        H, W = self.labels.shape
        y0, y1 = max(0, sl[0].start - self.pad), min(H, sl[0].stop + self.pad)
        x0, x1 = max(0, sl[1].start - self.pad), min(W, sl[1].stop + self.pad)
        existing = load_nucleus_annotation(self.out, nid)
        if existing is not None:
            yx, src = existing[["y_px", "x_px"]].to_numpy(float) - [y0, x0], existing["source"].astype(str).tolist()
        elif self.proposals:
            f = self.foci[self.foci["nucleus"] == nid]
            yx = f[["centroid_y_px", "centroid_x_px"]].to_numpy(float) - [y0, x0]
            src = [PROPOSAL] * len(yx)
        else:  # blind annotation: start empty
            yx, src = np.empty((0, 2)), []
        return Crop(title=f"{self.image.name} | nucleus {nid}", foci=self.proj[self.foci_c, y0:y1, x0:x1],
                    nuclear=self.proj[self.nuc_c, y0:y1, x0:x1], mask=self.labels[y0:y1, x0:x1] == nid,
                    offset=(y0, x0), points=yx, sources=src, resumed=existing is not None)

    def persist(self, i: int, yx_full: np.ndarray, sources: list[str], status: str) -> Path:
        from .annotations import save_nucleus_annotation, update_session

        nid = self.ids[i]
        path = save_nucleus_annotation(self.out, nid, yx_full, sources, self.px, self.user)
        if status == "points":
            update_session(self.out, nuclei_done=[nid], not_empty=[nid], annotator=self.user)
        elif status == "empty":
            update_session(self.out, nuclei_done=[nid], nuclei_empty=[nid], annotator=self.user)
        else:
            update_session(self.out, not_done=[nid], annotator=self.user)
        return path

    def session(self) -> dict[str, Any]:
        return json.loads((self.out / "annotation_session.json").read_text(encoding="utf-8"))
