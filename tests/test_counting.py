"""Hand-counting session + window, segmentation review, and how exclusions flow through the stages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import fake_segmenter

from focicounter import exclusions, stages
from focicounter.analysis import Analysis, create_analysis
from focicounter.config import load_settings
from focicounter.counting import BAD, COUNTED, SKIPPED, TODO, CountingSession


@pytest.fixture
def sampled(experiment, tmp_path):
    input_dir, truth = experiment
    s = load_settings(None, ["segmentation.drop_edge=false", "sampling.n_nuclei=6", "sampling.min_fields=3",
                             "calibration.search={classical: {k: [3.0, 6.0]}}"])
    a = create_analysis(input_dir, "cnt", s, root=tmp_path / "an", hash_inputs=False)
    stages.segment(a, segmenter=fake_segmenter)
    stages.sample(a)
    return Analysis(a.root), truth


def _manual(a):
    return pd.read_csv(a.path(*stages.MANUAL_TABLE)).set_index("order")


def test_session_counts_zero_skip_bad_restore(sampled):
    a, _ = sampled
    s = CountingSession(a.root, annotator="tester")
    assert s.n == 6 and s.statuses() == [TODO] * 6 and s.next_todo() == 0
    c = s.crop(0)
    assert c.target.any() and c.outlines.shape == c.target.shape + (4,)
    cy, cx = np.argwhere(c.target).mean(axis=0)
    assert s.inside(0, (cy, cx)) and not s.inside(0, (0, 0))   # corner of the crop is background

    s.save_points(0, np.array([[1.0, 2.0], [3.0, 4.0]]) + c.offset)
    assert s.status(0) == COUNTED and s.count_of(0) == 2 and _manual(a).loc[1, "manual_count"] == 2
    s.save_points(0, np.empty((0, 2)))                 # all marks removed -> not counted again
    assert s.status(0) == TODO
    s.save_points(0, np.array([[5.0, 5.0]]))
    assert not s.mark_zero(0)                          # refused: still has a mark
    assert s.mark_zero(1) and s.count_of(1) == 0 and s.status(1) == COUNTED

    group2 = s.sample.loc[2, "group"]
    j = s.skip(2)                                      # replaced by a new nucleus of the same group
    assert s.status(2) == SKIPPED and j == 6 and s.n == 7 and s.sample.loc[6, "group"] == group2
    k = s.mark_bad(3)
    assert s.status(3) == BAD and k == 7 and s.n == 8
    assert s.uid(3) in exclusions.excluded_ids(a)      # bad outline -> excluded from results too
    assert _manual(a).loc[3, "exclude"] == "skipped" and _manual(a).loc[4, "exclude"] == "bad outline"

    s.restore(3)
    assert s.status(3) == TODO and s.uid(3) not in exclusions.excluded_ids(a)
    assert s.add_more(3) == 3 and s.n == 11
    assert s.summary() == {"total": 11, "counted": 2, "skipped": 1, "bad": 0, "todo": 8}
    assert not s.all_done()


def test_next_step_follows_the_workflow(sampled):
    from focicounter.cli import next_step

    a, _ = sampled
    assert next_step(a).startswith("hand-count 6 more nuclei")
    s = CountingSession(a.root, replace=False)
    for i in range(s.n):
        s.save_points(i, np.array([[float(i), 0.0]]))
    assert next_step(Analysis(a.root)).startswith("tune the counting")


def test_manual_counts_ignore_excluded_nuclei(sampled):
    a, _ = sampled
    s = CountingSession(a.root, replace=False)
    for i in range(s.n):
        s.save_points(i, np.array([[float(i), 0.0]] * (i + 1)))
    exclusions.add(a, s.uid(0), source="review")       # excluded in the review after counting
    s.skip(1)
    counts = stages.read_manual_counts(a)
    assert s.uid(0) not in counts.index and s.uid(1) not in counts.index and len(counts) == 4
    assert s.all_done()


def test_sample_count_and_segment_respect_exclusions(sampled):
    a, truth = sampled
    nuclei = pd.read_csv(a.path(*stages.NUCLEI_TABLE))
    bad = set(nuclei["nucleus_uid"].iloc[:6])
    for u in bad:
        exclusions.add(a, u)
    smp = stages.sample(a, force=True)
    assert not set(smp["nucleus_uid"]) & bad
    new = stages.sample(a, add=4)
    assert not set(new["nucleus_uid"]) & bad

    # hand counts = truth, calibrate, count: excluded nuclei are flagged and left out of the results
    manual = pd.read_csv(a.path(*stages.MANUAL_TABLE))
    smp = pd.read_csv(a.path(*stages.SAMPLE_TABLE)).set_index("nucleus_uid")
    manual["manual_count"] = [truth[smp.loc[u, "field_id"]][int(smp.loc[u, "nucleus"]) - 1]
                              for u in manual["nucleus_uid"]]
    manual.to_csv(a.path(*stages.MANUAL_TABLE), index=False)
    stages.calibrate(a)
    per_nuc = stages.count(a)
    assert per_nuc.loc[per_nuc["nucleus_uid"].isin(bad), "excluded"].all()
    assert a.stage("count").n_excluded == len(bad)
    xl = pd.read_excel(a.path("results.xlsx"), sheet_name=None)
    assert not set(xl["Simple"]["nucleus_uid"]) & bad
    assert set(xl["Excluded"]["nucleus_uid"]) == bad
    assert xl["Group summary"]["n_nuclei"].sum() == len(nuclei) - len(bad)
    assert xl["Advanced"]["excluded"].sum() == len(bad)

    stages.segment(a, segmenter=fake_segmenter)        # new masks: old exclusions are void
    assert exclusions.excluded_ids(a) == set()


def test_suspicious_flags_size_and_shape():
    df = pd.DataFrame({"field_id": ["f"] * 5, "area_um2": [100, 100, 100, 300, 20],
                       "solidity": [0.97, 0.80, 0.97, 0.97, 0.97]})
    r = exclusions.suspicious(df)
    assert r[0] == "" and "irregular" in r[1] and "large" in r[3] and "small" in r[4]


def test_review_session_toggle(sampled):
    from focicounter.review import ReviewSession

    a, _ = sampled
    rs = ReviewSession(a.root)
    fid = rs.fields[0]
    assert rs.toggle(fid, 1) is True and rs.excluded(fid) == {1}
    labels = stages.load_mask(a.nuclei_mask(fid))
    ov = rs.overlay(labels, fid)
    assert ov[labels == 1][:, 0].max() == pytest.approx(1.0)  # excluded nucleus drawn red
    assert rs.toggle(fid, 1) is False and rs.excluded(fid) == set()
    assert rs.finish()["n_excluded"] == 0 and Analysis(a.root).stage("review") is not None


# ---- the real napari windows, headless ----------------------------------------------------------

def _viewer_or_skip(make):
    pytest.importorskip("napari")
    try:
        return make()
    except ImportError:
        raise  # napari/Qt mismatch is a real environment bug: fail loudly
    except Exception as e:  # pragma: no cover - no display / OpenGL
        pytest.skip(f"napari viewer unavailable: {e}")


def test_counting_window_clicks_and_finish(sampled):
    from focicounter.counting import CountingWindow

    a, _ = sampled
    s = CountingSession(a.root, annotator="tester", replace=False)
    done = []
    w = _viewer_or_skip(lambda: CountingWindow(s, show=False, on_all_done=lambda win: done.append(True)))
    try:
        c = s.crop(0)
        centre = np.argwhere(c.target).mean(axis=0)
        assert w.add_mark(centre) and w.add_mark(centre + 3)
        assert not w.add_mark((0, 0))                  # outside the blue outline: refused
        assert s.count_of(0) == 2
        assert w.remove_mark(centre + 3.5) and s.count_of(0) == 1
        w.next()
        assert w.i == 1
        w.zero()                                       # 0 foci -> moves on to the next to-do
        assert s.count_of(1) == 0 and w.i == 2
        w.skip()
        w.bad()
        assert s.status(2) == SKIPPED and s.status(3) == BAD and not done
        for _ in range(2):
            w.add_mark(np.argwhere(s.crop(w.i).target).mean(axis=0))
            w.next()
        assert s.all_done() and done == [True]         # told once, when the last nucleus was done
        w.brightness(+1)
        w.toggle_nuclear()
        w.toggle_outlines()
        w.load(3)
        assert w.b_restore.isVisibleTo(w.panel)
        w.restore()
        assert s.status(3) == TODO
        w.more()
        assert s.n == 11 and w.i == 6                  # 5 added, window jumps to the first new one
    finally:
        w.close()


def test_review_window_click_toggles(sampled):
    from focicounter.review import ReviewSession, ReviewWindow

    a, _ = sampled
    rs = ReviewSession(a.root)
    closed = []
    w = _viewer_or_skip(lambda: ReviewWindow(rs, show=False, on_finish=lambda win: closed.append(True)))
    try:
        ys, xs = np.nonzero(w.labels == 1)
        assert w.click((ys.mean(), xs.mean())) is True
        assert w.click((0, 0)) is None or w.labels[0, 0] != 0
        assert rs.excluded(rs.fields[0]) == {1}
        for _ in range(rs.n):
            w.next()
        assert closed == [True]
    finally:
        w.viewer.close()
