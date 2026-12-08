"""Hand-counting the calibration sample: the logic (``CountingSession``) and the window
(``CountingWindow``, napari + a panel of plain buttons).

What the user does, one nucleus at a time (blind: no file or group names are shown):

* left-click a focus to mark it, right-click a mark to remove it; scroll = zoom, drag = move;
* "No foci (0)" when the nucleus truly has none;
* "Skip" when it cannot be counted (blurry, too dense ...): left out of the calibration;
* "Bad outline" when the blue outline is wrong (two nuclei merged, cut, debris ...): left out of
  the calibration AND of the final results (see exclusions.py);
* skipped / bad nuclei are replaced by a new random nucleus of the same group (blind), so the
  sample keeps its size; "Count 5 more" adds nuclei at any time.

Every click is saved immediately to ``calibration/points/<nucleus>.csv`` and
``calibration/manual_counts.csv``, so the window can be closed at any moment and reopened later.
When every nucleus is done, the window says so and offers to close itself or add more nuclei.
"""

from __future__ import annotations

import getpass
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from . import exclusions
from .analysis import Analysis, safe_id
from .stages import MANUAL_TABLE, SAMPLE_TABLE, add_to_sample, is_excluded, load_mask

TODO, COUNTED, SKIPPED, BAD = "to do", "counted", "skipped", "bad outline"
SKIP_TEXT, BAD_TEXT = "skipped", "bad outline"
CONTEXT_UM = 6.0      # neighbourhood shown around the nucleus (its neighbours' outlines too)
CLICK_SLACK_UM = 0.3  # a click this close outside the outline still counts for the nucleus
OUTLINE_TARGET = (0.25, 0.65, 1.0, 1.0)   # the nucleus being counted: blue
OUTLINE_OTHER = (1.0, 0.85, 0.2, 0.45)    # its neighbours: faint yellow


@dataclass
class Crop:
    """One nucleus with its surroundings. Coordinates are crop pixels; ``offset`` maps to the image."""

    foci: np.ndarray
    nuclear: np.ndarray
    target: np.ndarray        # bool mask of the nucleus being counted
    outlines: np.ndarray      # RGBA overlay: target outline + neighbours' outlines
    offset: tuple[int, int]
    box: tuple[int, int, int, int]  # y0, y1, x0, x1 of the nucleus itself (crop coordinates)
    pixel_size_um: float


class CountingSession:
    """Everything the counting window does, without any GUI (testable, scriptable)."""

    def __init__(self, analysis_dir: str | Path, annotator: str | None = None, replace: bool = True):
        self.a = Analysis(analysis_dir)
        self.a.require("sample")
        self.user = annotator or getpass.getuser()
        self.replace = replace
        self._crops: dict[str, Crop] = {}
        self._reload()

    # ---- tables ------------------------------------------------------------------------------
    def _reload(self) -> None:
        self.sample = pd.read_csv(self.a.path(*SAMPLE_TABLE)).sort_values("order").reset_index(drop=True)

    def _manual(self) -> pd.DataFrame:
        m = pd.read_csv(self.a.path(*MANUAL_TABLE), dtype={"exclude": object, "note": object})
        m["manual_count"] = m["manual_count"].astype("Int64")
        return m

    def _set(self, i: int, **cols) -> None:
        m = self._manual()
        row = m["nucleus_uid"] == self.uid(i)
        for k, v in cols.items():
            m.loc[row, k] = v
        m.to_csv(self.a.path(*MANUAL_TABLE), index=False)

    # ---- items -------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.sample)

    def uid(self, i: int) -> str:
        return str(self.sample.loc[i, "nucleus_uid"])

    def order(self, i: int) -> int:
        return int(self.sample.loc[i, "order"])

    def statuses(self) -> list[str]:
        m = self._manual().set_index("nucleus_uid")
        bad_ids = exclusions.excluded_ids(self.a)
        excl = is_excluded(m.reset_index()).to_numpy()
        out = []
        for u in self.sample["nucleus_uid"]:
            j = m.index.get_loc(u)
            if u in bad_ids or (excl[j] and str(m.iloc[j]["exclude"]).strip().lower().startswith("bad")):
                out.append(BAD)
            elif excl[j]:
                out.append(SKIPPED)
            elif pd.notna(m.iloc[j]["manual_count"]):
                out.append(COUNTED)
            else:
                out.append(TODO)
        return out

    def status(self, i: int) -> str:
        return self.statuses()[i]

    def count_of(self, i: int) -> int | None:
        v = self._manual().set_index("nucleus_uid").loc[self.uid(i), "manual_count"]
        return None if pd.isna(v) else int(v)

    def next_todo(self, after: int = -1) -> int | None:
        st = self.statuses()
        for j in list(range(after + 1, self.n)) + list(range(0, after + 1)):
            if st[j] == TODO:
                return j
        return None

    def all_done(self) -> bool:
        return self.next_todo() is None

    def summary(self) -> dict[str, int]:
        st = self.statuses()
        return {"total": self.n, "counted": st.count(COUNTED), "skipped": st.count(SKIPPED),
                "bad": st.count(BAD), "todo": st.count(TODO)}

    # ---- points ------------------------------------------------------------------------------
    def points_file(self, i: int) -> Path:
        return self.a.path("calibration", "points", f"{safe_id(self.uid(i))}.csv")

    def load_points(self, i: int) -> np.ndarray:
        """Saved foci of nucleus ``i`` in full-image pixel coordinates, shape (n, 2)."""
        pf = self.points_file(i)
        if not pf.exists():
            return np.empty((0, 2))
        return pd.read_csv(pf)[["y_px", "x_px"]].to_numpy(float).reshape(-1, 2)

    def save_points(self, i: int, yx_full: np.ndarray) -> None:
        """Save the marks; the hand count is their number (no marks = not counted yet, unless 0 was
        confirmed with ``mark_zero``)."""
        yx = np.asarray(yx_full, float).reshape(-1, 2)
        pd.DataFrame({"y_px": yx[:, 0], "x_px": yx[:, 1], "source": "added", "annotator": self.user}) \
            .to_csv(self.points_file(i), index=False)
        if self.status(i) in (SKIPPED, BAD):
            return
        self._set(i, manual_count=len(yx) if len(yx) else pd.NA)

    def mark_zero(self, i: int) -> bool:
        """Confirm the nucleus has no foci. Refused (False) while it still has marks."""
        if len(self.load_points(i)):
            return False
        self.save_points(i, np.empty((0, 2)))
        self._set(i, manual_count=0, exclude=pd.NA)
        return True

    # ---- skip / bad / restore / more ---------------------------------------------------------
    def _replacement(self, i: int) -> int | None:
        if not self.replace:
            return None
        group = str(self.sample.loc[i, "group"])
        new = add_to_sample(self.a, 1, group=group)
        self._reload()
        return self.n - 1 if len(new) else None

    def skip(self, i: int) -> int | None:
        """Leave nucleus ``i`` out of the calibration. Returns the index of its replacement, if any."""
        if self.status(i) == SKIPPED:
            return None
        self._set(i, exclude=SKIP_TEXT)
        return self._replacement(i)

    def mark_bad(self, i: int) -> int | None:
        """The outline is wrong: leave the nucleus out of the calibration and of the results."""
        if self.status(i) == BAD:
            return None
        self._set(i, exclude=BAD_TEXT)
        exclusions.add(self.a, self.uid(i), reason="bad outline (seen while counting)", source="counting")
        return self._replacement(i)

    def restore(self, i: int) -> None:
        """Undo skip / bad outline: the nucleus is counted after all."""
        exclusions.remove(self.a, self.uid(i))
        n_pts = len(self.load_points(i))
        self._set(i, exclude=pd.NA, manual_count=n_pts if n_pts else pd.NA)

    def add_more(self, k: int = 5) -> int:
        """Add ``k`` new random nuclei (all groups in turn). Returns how many were added."""
        before = self.n
        add_to_sample(self.a, k)
        self._reload()
        return self.n - before

    # ---- images ------------------------------------------------------------------------------
    def crop(self, i: int) -> Crop:
        u = self.uid(i)
        if u not in self._crops:
            self._load_field(str(self.sample.loc[i, "field_id"]))
        return self._crops[u]

    def _load_field(self, field_id: str) -> None:
        """Cut out every sampled nucleus of this field at once (each image is read only once)."""
        from .imaging import load_field

        s = self.a.settings
        img = load_field(self.a.field(field_id), s)
        labels = load_mask(self.a.nuclei_mask(field_id))
        foci, nuclear, px = img.channel(s.channels.foci[0]), img.channel(s.channels.nuclear), img.pixel_size_um
        objs = ndi.find_objects(labels)
        pad = int(np.ceil(CONTEXT_UM / px))
        H, W = labels.shape
        rows = self.sample[self.sample["field_id"] == field_id]
        for _, r in rows.iterrows():
            nid = int(r["nucleus"])
            sl = objs[nid - 1] if nid - 1 < len(objs) else None
            if sl is None:
                raise ValueError(f"nucleus {r['nucleus_uid']} is not in its mask: re-run `segment`")
            y0, y1 = max(0, sl[0].start - pad), min(H, sl[0].stop + pad)
            x0, x1 = max(0, sl[1].start - pad), min(W, sl[1].stop + pad)
            lab = labels[y0:y1, x0:x1]
            target = lab == nid
            rgba = np.zeros(lab.shape + (4,), np.float32)
            rgba[find_boundaries(np.where(target, 0, lab), mode="inner")] = OUTLINE_OTHER
            edge = find_boundaries(target, mode="inner")
            rgba[ndi.binary_dilation(edge) & ~target | edge] = OUTLINE_TARGET
            self._crops[str(r["nucleus_uid"])] = Crop(
                foci=np.asarray(foci[y0:y1, x0:x1]), nuclear=np.asarray(nuclear[y0:y1, x0:x1]),
                target=target, outlines=rgba, offset=(y0, x0),
                box=(sl[0].start - y0, sl[0].stop - y0, sl[1].start - x0, sl[1].stop - x0), pixel_size_um=px)

    def inside(self, i: int, yx_crop: np.ndarray) -> bool:
        """Is a click (crop coordinates) on the nucleus being counted (or just at its edge)?"""
        c = self.crop(i)
        y, x = (int(round(v)) for v in yx_crop)
        if not (0 <= y < c.target.shape[0] and 0 <= x < c.target.shape[1]):
            return False
        slack = max(1, int(round(CLICK_SLACK_UM / c.pixel_size_um)))
        y0, y1, x0, x1 = max(0, y - slack), y + slack + 1, max(0, x - slack), x + slack + 1
        return bool(c.target[y0:y1, x0:x1].any())


# ---- the window ----------------------------------------------------------------------------------

HELP = (
    "<b>How to count</b><br>"
    "&bull; <b>Left-click</b> each focus (bright dot) inside the <span style='color:#4ea3ff'>blue</span> "
    "outline.<br>"
    "&bull; <b>Right-click</b> a mark to remove it.<br>"
    "&bull; Scroll to zoom, drag to move the image.<br>"
    "&bull; Faint yellow lines are neighbouring nuclei: ignore them.<br><br>"
    "Everything is <b>saved automatically</b>. You can close this window at any time and continue later."
)


class CountingWindow:
    """napari viewer + a side panel of buttons around a ``CountingSession``."""

    def __init__(self, session: CountingSession, show: bool = True,
                 on_all_done: Callable[[CountingWindow], None] | None = None):
        quiet_napari()
        import napari

        self.s = session
        self.show = show
        self.i = 0
        self.contrast_hi = 99.8
        self.done_announced = False
        self.on_all_done = on_all_done
        self.viewer = napari.Viewer(title="FociCounter - hand counting", show=show)
        self._layers_made = False
        self._build_panel()
        self._bind_keys()
        self.viewer.mouse_drag_callbacks.append(self._on_mouse)
        start = self.s.next_todo()
        self.load(0 if start is None else start)
        if show:
            _bring_to_front(self.viewer)
            self._zoom_to(self.s.crop(self.i))  # re-fit now that the window has its real size
        if start is None:  # reopened after finishing: say so in the panel, no pop-up before the window shows
            self.done_announced = True
            self.msg.setText("All nuclei are already done. You can review them, add more with "
                             "'Count 5 more nuclei', or close the window.")

    # ---- panel -------------------------------------------------------------------------------
    def _build_panel(self) -> None:
        from qtpy.QtWidgets import QGridLayout, QLabel, QPushButton, QVBoxLayout, QWidget

        w = QWidget()
        lay = QVBoxLayout(w)
        self.title = QLabel()
        self.title.setStyleSheet("font-size: 16pt; font-weight: bold;")
        self.state = QLabel()
        self.state.setStyleSheet("font-size: 12pt;")
        self.state.setWordWrap(True)
        self.progress = QLabel()
        self.progress.setWordWrap(True)
        help_ = QLabel(HELP)
        help_.setWordWrap(True)
        self.msg = QLabel()
        self.msg.setWordWrap(True)
        self.msg.setStyleSheet("color: #ffb347;")
        for x in (self.title, self.state, self.progress, help_, self.msg):
            lay.addWidget(x)

        def button(text: str, fn: Callable[[], None], tip: str = "") -> QPushButton:
            b = QPushButton(text)
            b.setMinimumHeight(34)
            b.setToolTip(tip)
            b.clicked.connect(lambda *_: fn())
            return b

        nav = QGridLayout()
        nav.addWidget(button("<  Back  (P)", self.back, "previous nucleus"), 0, 0)
        nav.addWidget(button("Next  >  (N)", self.next, "next nucleus"), 0, 1)
        lay.addLayout(nav)
        self.b_zero = button("No foci in this nucleus (0)", self.zero, "confirm the nucleus has 0 foci")
        self.b_skip = button("Skip: I can't count this one  (S)", self.skip,
                             "left out of the calibration; replaced by another nucleus")
        self.b_bad = button("Bad outline: exclude this nucleus  (X)", self.bad,
                            "the blue outline is wrong (merged, cut, debris): left out of calibration "
                            "AND results; replaced by another nucleus")
        self.b_restore = button("Count this nucleus after all", self.restore)
        for b in (self.b_zero, self.b_skip, self.b_bad, self.b_restore):
            lay.addWidget(b)
        view = QGridLayout()
        view.addWidget(button("Brighter  (B)", lambda: self.brightness(+1)), 0, 0)
        view.addWidget(button("Darker  (D)", lambda: self.brightness(-1)), 0, 1)
        view.addWidget(button("Show / hide DNA stain", self.toggle_nuclear), 1, 0)
        view.addWidget(button("Show / hide outlines", self.toggle_outlines), 1, 1)
        lay.addLayout(view)
        lay.addWidget(button("Count 5 more nuclei", self.more,
                             "more hand counts = a more reliable calibration"))
        b_close = button("Finished: save and close", self.close)
        b_close.setStyleSheet("font-weight: bold;")
        lay.addWidget(b_close)
        lay.addStretch(1)
        self.panel = w
        self.viewer.window.add_dock_widget(w, area="right", name="Counting")
        _simplify_napari(self.viewer)

    def _bind_keys(self) -> None:
        keys = {"n": self.next, "p": self.back, "s": self.skip, "x": self.bad,
                "b": lambda: self.brightness(+1), "d": lambda: self.brightness(-1)}
        for k, fn in keys.items():
            self.viewer.bind_key(k, lambda *_, f=fn: f(), overwrite=True)

    # ---- display -----------------------------------------------------------------------------
    def _limits(self, img: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
        vals = img[mask] if mask.any() else img.ravel()
        lo, hi = np.percentile(vals, (0.5, self.contrast_hi))
        return float(lo), float(max(hi, lo + 1))

    def load(self, i: int) -> None:
        self.i = i
        c = self.s.crop(i)
        v = self.viewer
        pts = self.s.load_points(i) - np.array(c.offset, float)
        size = max(5.0, 0.45 / c.pixel_size_um)
        if not self._layers_made:
            self.l_nuc = v.add_image(c.nuclear, name="DNA stain", colormap="blue", blending="additive",
                                     visible=False, contrast_limits=self._limits(c.nuclear, c.target))
            self.l_foci = v.add_image(c.foci, name="foci", colormap="gray", blending="additive",
                                      contrast_limits=self._limits(c.foci, c.target))
            self.l_out = v.add_image(c.outlines, name="outlines", rgb=True, blending="translucent")
            self.l_pts = v.add_points(pts, name="marks", size=size, symbol="ring", face_color="#00e5ff",
                                      border_width=0)
            self.l_pts.mode = "pan_zoom"
            self._layers_made = True
        else:
            self.l_nuc.data = c.nuclear
            self.l_nuc.contrast_limits = self._limits(c.nuclear, c.target)
            self.l_foci.data = c.foci
            self.l_foci.contrast_limits = self._limits(c.foci, c.target)
            self.l_out.data = c.outlines
            self.l_pts.data = pts
            self.l_pts.size = size
        self._zoom_to(c)
        self.msg.setText("")
        self.refresh()

    def _zoom_to(self, c: Crop) -> None:
        v = self.viewer
        v.reset_view()
        y0, y1, x0, x1 = c.box
        H, W = c.target.shape
        v.camera.center = (0.0, (y0 + y1) / 2, (x0 + x1) / 2)[-len(v.camera.center):]
        v.camera.zoom = v.camera.zoom * 0.9 * min(H / max(y1 - y0, 1), W / max(x1 - x0, 1))

    def refresh(self) -> None:
        st = self.s.status(self.i)
        n_marks = len(self.l_pts.data)
        self.title.setText(f"Nucleus {self.i + 1} of {self.s.n}")
        text = {TODO: f"{n_marks} foci marked" if n_marks else "Not counted yet",
                COUNTED: f"Counted: {self.s.count_of(self.i)} foci",
                SKIPPED: "Skipped (not used for calibration)",
                BAD: "Excluded: bad outline (not used anywhere)"}[st]
        self.state.setText(text)
        sm = self.s.summary()
        extra = ", ".join(f"{sm[k]} {lbl}" for k, lbl in (("skipped", "skipped"), ("bad", "bad outline")) if sm[k])
        self.progress.setText(f"Done: {sm['total'] - sm['todo']} of {sm['total']}" + (f" ({extra})" if extra else "")
                              + f"<br>Usable hand counts: {sm['counted']} (at least 10 recommended)")
        excluded = st in (SKIPPED, BAD)
        self.b_restore.setVisible(excluded)
        for b in (self.b_zero, self.b_skip, self.b_bad):
            b.setEnabled(not excluded)
        self.viewer.title = f"FociCounter - hand counting - nucleus {self.i + 1} of {self.s.n}"

    # ---- mouse: left click = add, right click = remove, drag = pan --------------------------------
    def _on_mouse(self, viewer, event):
        if event.button not in (1, 2):
            return
        cam0 = (np.array(viewer.camera.center, float), float(viewer.camera.zoom))
        pos0 = np.array(event.position, float)[-2:]
        yield
        while event.type == "mouse_move":
            yield
        cam1 = (np.array(viewer.camera.center, float), float(viewer.camera.zoom))
        moved = np.abs(cam1[0] - cam0[0]).max() * cam1[1] > 3 or abs(cam1[1] - cam0[1]) > 1e-6
        if moved:
            return
        if event.button == 1:
            self.add_mark(pos0)
        else:
            self.remove_mark(pos0)

    def add_mark(self, yx_crop) -> bool:
        if self.s.status(self.i) in (SKIPPED, BAD):
            self.msg.setText("This nucleus is skipped/excluded. Click 'Count this nucleus after all' first.")
            return False
        if not self.s.inside(self.i, yx_crop):
            self.msg.setText("That click was outside the blue outline, so it was not counted.")
            return False
        self.l_pts.add(np.asarray(yx_crop, float).reshape(1, 2))
        self._persist()
        return True

    def remove_mark(self, yx_crop) -> bool:
        data = np.asarray(self.l_pts.data, float).reshape(-1, 2)
        if not len(data):
            return False
        d = np.hypot(*(data - np.asarray(yx_crop, float)).T)
        j = int(d.argmin())
        if d[j] > max(4.0, 0.6 / self.s.crop(self.i).pixel_size_um):
            return False
        self.l_pts.data = np.delete(data, j, axis=0)
        self._persist()
        return True

    def _persist(self) -> None:
        c = self.s.crop(self.i)
        self.s.save_points(self.i, np.asarray(self.l_pts.data, float).reshape(-1, 2) + np.array(c.offset, float))
        self.msg.setText("")
        self.refresh()

    # ---- buttons ----------------------------------------------------------------------------
    def next(self) -> None:
        if self.i + 1 < self.s.n:
            self.load(self.i + 1)
        else:
            j = self.s.next_todo()
            if j is None:
                self._announce_done(force=True)
            else:
                self.load(j)
                self.msg.setText("Back to a nucleus that is not counted yet.")

    def back(self) -> None:
        if self.i > 0:
            self.load(self.i - 1)

    def zero(self) -> None:
        if not self.s.mark_zero(self.i):
            self.msg.setText("This nucleus still has marks. Remove them (right-click) before choosing 0.")
            return
        self.refresh()
        self._after_decision()

    def skip(self) -> None:
        if self.s.status(self.i) in (SKIPPED, BAD):
            return
        self.s.skip(self.i)
        self._after_decision()

    def bad(self) -> None:
        if self.s.status(self.i) == BAD:
            return
        self.s.mark_bad(self.i)
        self._after_decision()

    def restore(self) -> None:
        self.s.restore(self.i)
        self.done_announced = False
        self.refresh()

    def more(self) -> None:
        k = self.s.add_more(5)
        self.done_announced = False
        if k:
            self.load(self.s.n - k)
            self.msg.setText(f"{k} more nuclei added.")
        else:
            self.msg.setText("There are no more nuclei left to add.")
            self.refresh()

    def _after_decision(self) -> None:
        """Move on after 0 / skip / bad (the user decided about this nucleus)."""
        if self._check_done():
            self.refresh()
            return
        j = self.s.next_todo(self.i)
        self.load(self.i if j is None else j)

    def brightness(self, d: int) -> None:
        steps = [100.0, 99.95, 99.8, 99.5, 99.0, 98.0, 96.0]
        k = int(np.argmin([abs(x - self.contrast_hi) for x in steps]))
        self.contrast_hi = steps[min(max(k + d, 0), len(steps) - 1)]
        c = self.s.crop(self.i)
        self.l_foci.contrast_limits = self._limits(c.foci, c.target)

    def toggle_nuclear(self) -> None:
        self.l_nuc.visible = not self.l_nuc.visible

    def toggle_outlines(self) -> None:
        self.l_out.visible = not self.l_out.visible

    # ---- finishing ---------------------------------------------------------------------------
    def _check_done(self) -> bool:
        """After a 0 / skip / bad decision: announce once if that finished the sample.

        Clicking foci never triggers it (the user may still be marking the last nucleus); leaving
        the last nucleus with Next does.
        """
        if self.s.all_done():
            self._announce_done()
            return True
        return False

    def _announce_done(self, force: bool = False) -> None:
        if self.done_announced and not force:
            return
        self.done_announced = True
        sm = self.s.summary()
        if self.on_all_done is not None:
            self.on_all_done(self)
            return
        if not self.show:
            return
        from qtpy.QtWidgets import QMessageBox

        box = QMessageBox(self.viewer.window._qt_window)
        box.setWindowTitle("All done")
        box.setText(f"All {sm['total']} nuclei are done and saved.\n\n"
                    f"Usable hand counts: {sm['counted']}.\n\n"
                    "You can close this window now, or count 5 more nuclei for a more reliable result.")
        b_close = box.addButton("Close the window", QMessageBox.AcceptRole)
        box.addButton("Count 5 more", QMessageBox.ActionRole)
        box.addButton("Stay here", QMessageBox.RejectRole)
        box.exec_()
        clicked = box.clickedButton()
        if clicked is b_close:
            self.close()
        elif clicked is not None and clicked.text() == "Count 5 more":
            self.more()

    def close(self) -> None:
        self.viewer.close()


def quiet_napari() -> None:
    """Hide napari's developer warnings (Qt backend deprecation, theme detection): they mean
    nothing to the user and look like errors."""
    import logging
    import warnings

    for msg in (".*PyQt5 backend is deprecated.*", ".*System theme detection.*", ".*OpenGL_accelerate.*"):
        warnings.filterwarnings("ignore", message=msg)
    logging.getLogger("napari").setLevel(logging.ERROR)
    try:  # the PyQt5 notice is a pop-up toast driven by this module flag (napari 0.9)
        import napari._qt.qt_main_window as qmw

        qmw.SHOW_QT_WARNING = False
    except Exception:  # noqa: BLE001 - napari internals; cosmetic only
        pass


def _bring_to_front(viewer) -> None:
    try:
        from qtpy.QtWidgets import QApplication

        win = viewer.window._qt_window
        win.showMaximized()
        win.raise_()
        win.activateWindow()
        QApplication.processEvents()  # let the canvas take its maximized size before zooming
    except Exception:  # noqa: BLE001 - cosmetic only
        pass


def _simplify_napari(viewer) -> None:
    """Hide napari's layer list and layer controls: the counting panel is all the user needs."""
    try:
        qv = viewer.window._qt_viewer
        qv.dockLayerList.setVisible(False)
        qv.dockLayerControls.setVisible(False)
    except Exception:  # noqa: BLE001 - napari internals differ between versions; cosmetic only
        pass
