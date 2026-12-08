"""Segmentation review: look at every image with all nucleus outlines and click the bad ones away.

``ReviewSession`` is the logic (which nuclei are excluded, which look suspicious); ``ReviewWindow``
is the napari window. Colours: blue = nucleus OK, yellow = looks unusual (please check),
red = excluded. Clicking a nucleus toggles it. Everything is saved at once (exclusions.py).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from . import exclusions
from .analysis import Analysis
from .stages import NUCLEI_TABLE, load_mask, uid

OK_RGBA = (0.25, 0.65, 1.0, 0.9)
SUSPECT_RGBA = (1.0, 0.85, 0.1, 1.0)
EXCLUDED_EDGE = (1.0, 0.2, 0.2, 1.0)
EXCLUDED_FILL = (1.0, 0.2, 0.2, 0.30)


class ReviewSession:
    def __init__(self, analysis_dir: str | Path):
        self.a = Analysis(analysis_dir)
        self.a.require("segment")
        self.nuclei = pd.read_csv(self.a.path(*NUCLEI_TABLE))
        self.nuclei["suspect"] = exclusions.suspicious(self.nuclei)
        self.fields = [f.field_id for f in self.a.meta.fields]

    @property
    def n(self) -> int:
        return len(self.fields)

    def suspects(self, field_id: str) -> dict[int, str]:
        d = self.nuclei[(self.nuclei["field_id"] == field_id) & (self.nuclei["suspect"] != "")]
        return dict(zip(d["nucleus"].astype(int), d["suspect"]))

    def excluded(self, field_id: str) -> set[int]:
        prefix = f"{field_id}#"
        return {int(u[len(prefix):]) for u in exclusions.excluded_ids(self.a) if u.startswith(prefix)}

    def toggle(self, field_id: str, nucleus: int) -> bool:
        """Exclude / bring back one nucleus. Returns True if it is now excluded."""
        u = uid(field_id, nucleus)
        if nucleus in self.excluded(field_id):
            exclusions.remove(self.a, u)
            return False
        reason = self.suspects(field_id).get(nucleus) or "bad outline"
        exclusions.add(self.a, u, reason=reason, source="review")
        return True

    def n_suspect_fields(self) -> int:
        return int(self.nuclei.loc[self.nuclei["suspect"] != "", "field_id"].nunique())

    def overlay(self, labels: np.ndarray, field_id: str, width_um: float = 0.15) -> np.ndarray:
        """RGBA outlines, ~``width_um`` thick so they stay visible on a whole, zoomed-out image."""
        rgba = np.zeros(labels.shape + (4,), np.float32)
        excl, sus = self.excluded(field_id), set(self.suspects(field_id))
        px = self.a.field(field_id).pixel_size_um or self.a.settings.pixel_size_um or 0.1
        edges = find_boundaries(labels, mode="inner")
        n_iter = max(0, int(round(width_um / px)) - 1)
        if n_iter:
            edges = ndi.binary_dilation(edges, iterations=n_iter) & (labels > 0)
        rgba[edges] = OK_RGBA
        for ids, colour in ((sus - excl, SUSPECT_RGBA),):
            if ids:
                m = np.isin(labels, list(ids)) & edges
                rgba[m] = colour
        if excl:
            inside = np.isin(labels, list(excl))
            rgba[inside] = EXCLUDED_FILL
            rgba[inside & edges] = EXCLUDED_EDGE
        return rgba

    def finish(self) -> dict:
        n_excl = len(exclusions.excluded_ids(self.a))
        self.a.record_stage("review", n_excluded=n_excl)
        return {"n_excluded": n_excl}


REVIEW_HELP = (
    "<b>Check the nucleus outlines</b><br>"
    "&bull; <span style='color:#4ea3ff'>Blue</span> = looks fine.<br>"
    "&bull; <span style='color:#ffd919'>Yellow</span> = looks unusual (maybe two nuclei merged, or a "
    "fragment). Please check these.<br>"
    "&bull; <b>Click</b> a nucleus whose outline is wrong to exclude it: it turns "
    "<span style='color:#ff4040'>red</span>. Click again to bring it back.<br>"
    "&bull; Nuclei with <b>no outline</b> were not found or touch the image edge; they are not counted.<br>"
    "&bull; Scroll to zoom, drag to move.<br><br>"
    "Excluded nuclei are left out of the hand counting and of the final results. "
    "Everything is <b>saved automatically</b>."
)


class ReviewWindow:
    def __init__(self, session: ReviewSession, show: bool = True,
                 on_finish: Callable[[ReviewWindow], None] | None = None):
        from .counting import quiet_napari

        quiet_napari()
        import napari

        self.s = session
        self.show = show
        self.on_finish = on_finish
        self.k = 0
        self.labels: np.ndarray | None = None
        self.viewer = napari.Viewer(title="FociCounter - check nucleus outlines", show=show)
        self._made = False
        self._build_panel()
        for key, fn in {"n": self.next, "p": self.back}.items():
            self.viewer.bind_key(key, lambda *_, f=fn: f(), overwrite=True)
        self.viewer.mouse_drag_callbacks.append(self._on_mouse)
        self.load(0)
        if show:
            from .counting import _bring_to_front

            _bring_to_front(self.viewer)
            self.viewer.reset_view()  # re-fit now that the window has its real size

    def _build_panel(self) -> None:
        from qtpy.QtWidgets import QGridLayout, QLabel, QPushButton, QVBoxLayout, QWidget

        from .counting import _simplify_napari

        w = QWidget()
        lay = QVBoxLayout(w)
        self.title = QLabel()
        self.title.setStyleSheet("font-size: 16pt; font-weight: bold;")
        self.state = QLabel()
        self.state.setWordWrap(True)
        help_ = QLabel(REVIEW_HELP)
        help_.setWordWrap(True)
        for x in (self.title, self.state, help_):
            lay.addWidget(x)

        def button(text, fn):
            b = QPushButton(text)
            b.setMinimumHeight(34)
            b.clicked.connect(lambda *_: fn())
            return b

        nav = QGridLayout()
        nav.addWidget(button("<  Previous image  (P)", self.back), 0, 0)
        nav.addWidget(button("Next image  >  (N)", self.next), 0, 1)
        lay.addLayout(nav)
        b = button("Finished: save and close", self.finish)
        b.setStyleSheet("font-weight: bold;")
        lay.addWidget(b)
        lay.addStretch(1)
        self.viewer.window.add_dock_widget(w, area="right", name="Review")
        _simplify_napari(self.viewer)

    def load(self, k: int) -> None:
        from .imaging import load_field

        self.k = k
        fid = self.s.fields[k]
        fov = self.s.a.field(fid)
        img = load_field(fov, self.s.a.settings)
        nuc = img.channel(self.s.a.settings.channels.nuclear)
        self.labels = load_mask(self.s.a.nuclei_mask(fid))
        lo, hi = np.percentile(nuc, (0.5, 99.8))
        if not self._made:
            self.l_img = self.viewer.add_image(nuc, name="DNA stain", colormap="gray",
                                               contrast_limits=(float(lo), float(max(hi, lo + 1))))
            self.l_ov = self.viewer.add_image(self.s.overlay(self.labels, fid), name="outlines", rgb=True)
            self._made = True
        else:
            self.l_img.data = nuc
            self.l_img.contrast_limits = (float(lo), float(max(hi, lo + 1)))
            self.l_ov.data = self.s.overlay(self.labels, fid)
        self.viewer.reset_view()
        self.refresh()

    def refresh(self) -> None:
        fid = self.s.fields[self.k]
        n = int(self.labels.max()) if self.labels is not None else 0
        sus, excl = self.s.suspects(fid), self.s.excluded(fid)
        self.title.setText(f"Image {self.k + 1} of {self.s.n}")
        self.state.setText(f"{n} nuclei here; {len(set(sus) - excl)} yellow to check; {len(excl)} excluded.<br>"
                           f"Excluded in all images: {len(exclusions.excluded_ids(self.s.a))}")
        self.viewer.title = f"FociCounter - check nucleus outlines - image {self.k + 1} of {self.s.n}"

    def click(self, yx) -> bool | None:
        """Toggle the nucleus under ``yx`` (image pixels). None if the click hit no nucleus."""
        y, x = (int(round(v)) for v in yx)
        if self.labels is None or not (0 <= y < self.labels.shape[0] and 0 <= x < self.labels.shape[1]):
            return None
        nid = int(self.labels[y, x])
        if nid == 0:
            return None
        fid = self.s.fields[self.k]
        now = self.s.toggle(fid, nid)
        self.l_ov.data = self.s.overlay(self.labels, fid)
        self.refresh()
        return now

    def _on_mouse(self, viewer, event):
        if event.button != 1:
            return
        cam0 = (np.array(viewer.camera.center, float), float(viewer.camera.zoom))
        pos0 = np.array(event.position, float)[-2:]
        yield
        while event.type == "mouse_move":
            yield
        c1, z1 = np.array(viewer.camera.center, float), float(viewer.camera.zoom)
        if np.abs(c1 - cam0[0]).max() * z1 > 3 or abs(z1 - cam0[1]) > 1e-6:
            return  # it was a drag (pan), not a click
        self.click(pos0)

    def next(self) -> None:
        if self.k + 1 < self.s.n:
            self.load(self.k + 1)
        else:
            self.finish(ask=True)

    def back(self) -> None:
        if self.k > 0:
            self.load(self.k - 1)

    def finish(self, ask: bool = False) -> None:
        res = self.s.finish()
        if self.on_finish is not None:
            self.on_finish(self)
            return
        if self.show and ask:
            from qtpy.QtWidgets import QMessageBox

            r = QMessageBox.question(self.viewer.window._qt_window, "All images checked",
                                     f"That was the last image. {res['n_excluded']} nuclei are excluded.\n\n"
                                     "Close the window now?")
            if r != QMessageBox.Yes:
                return
        self.viewer.close()
