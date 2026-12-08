"""Headless check of the napari annotator (viewer created with show=False)."""

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml

napari = pytest.importorskip("napari")


@pytest.fixture
def fake_run(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(100, 200, size=(2, 3, 120, 160)).astype(np.uint16)  # C Z Y X
    img_path = tmp_path / "fake.ome.tif"
    tifffile.imwrite(img_path, img, ome=True, metadata={
        "axes": "CZYX", "PhysicalSizeX": 0.1, "PhysicalSizeY": 0.1,
        "Channel": {"Name": ["DAPI", "GFP"]}})
    labels = np.zeros((120, 160), np.int32)
    labels[20:60, 20:60] = 1
    labels[60:110, 90:150] = 2
    run = tmp_path / "outputs" / "run1"
    run.mkdir(parents=True)
    np.save(run / "nuclei_labels.npy", labels)
    cfg = {"nuclear_channel": "DAPI", "foci_channels": ["GFP"], "projection": {"mode": "mip"}}
    (run / "config_used.yaml").write_text(yaml.safe_dump(cfg))
    pd.DataFrame(dict(channel="GFP", nucleus=[1, 1, 2], centroid_y_px=[30.0, 40.0, 80.0],
                      centroid_x_px=[30.0, 50.0, 100.0])).to_csv(run / "foci.csv", index=False)
    pd.DataFrame(dict(channel="GFP", nucleus=[1, 2], n_foci=[2, 1])).to_csv(run / "nuclei.csv", index=False)
    return img_path, run, tmp_path / "ann"


def test_annotator_roundtrip(fake_run):
    from focicounter.annotations import load_annotations
    from focicounter.annotator import Annotator

    img_path, run, ann_root = fake_run
    try:
        ann = Annotator(img_path, run, nuclei=[1, 2], annotator="tester", out_root=ann_root, show=False)
    except ImportError:  # napari/Qt version mismatch is a real environment bug: fail loudly
        raise
    except Exception as e:  # pragma: no cover - no display / OpenGL (e.g. headless CI)
        pytest.skip(f"napari viewer unavailable: {e}")
    try:
        assert ann.nucleus == 1 and len(ann.points.data) == 2
        y0, _, x0, _ = ann.box
        ann.points.selected_data = {0}
        ann.points.remove_selected()  # user deletes a proposal
        ann.points.add(np.array([[35.0 - y0, 25.0 - x0]]))  # user adds a missed focus
        assert ann.points.features["source"].astype(str).tolist() == ["proposal_kept", "added"]
        ann.step(1)  # autosave nucleus 1, go to nucleus 2
        assert ann.nucleus == 2
        ann.save()
        ann.step(-1)  # back to 1: resumes from saved file
        assert len(ann.points.data) == 2
        ann.cycle_gamma()
        ann.cycle_contrast()
    finally:
        ann.viewer.close()

    gt = load_annotations(ann_root / img_path.stem)
    assert gt.attrs["nuclei"] == [1, 2]
    n1 = gt[gt.nucleus == 1].sort_values("x_px")
    assert n1[["y_px", "x_px"]].to_numpy().tolist() == [[35.0, 25.0], [40.0, 50.0]]
    assert n1.source.tolist() == ["added", "proposal_kept"]
    assert n1.y_um.tolist() == pytest.approx([3.5, 4.0]) and (n1.annotator == "tester").all()
    sess = (ann_root / img_path.stem / "annotation_session.json").read_text()
    assert '"run_id": "run1"' in sess


def test_annotator_blind_mode(fake_run):
    from focicounter.annotator import Annotator

    img_path, run, ann_root = fake_run
    try:
        ann = Annotator(img_path, run, nuclei=[1, 2], annotator="tester", out_root=ann_root, show=False,
                        proposals=False)
    except ImportError:  # napari/Qt version mismatch is a real environment bug: fail loudly
        raise
    except Exception as e:  # pragma: no cover - no display / OpenGL (e.g. headless CI)
        pytest.skip(f"napari viewer unavailable: {e}")
    try:
        assert len(ann.points.data) == 0 and ann.out.name == "fake.ome_blind"
        y0, _, x0, _ = ann.box
        ann.points.add(np.array([[30.0 - y0, 30.0 - x0]]))
        assert ann.points.features["source"].astype(str).tolist() == ["added"]
        ann.step(1)
        assert len(ann.points.data) == 0  # nucleus 2 also starts empty
        ann.step(1)  # skip nucleus 2 without points -> must not count as 0 foci
        assert ann.session()["nuclei_done"] == [1]
        ann.step(1)  # back on nucleus 2: mark it truly empty
        ann.mark_empty()
        assert ann.session()["nuclei_done"] == [1, 2] and ann.session()["nuclei_empty"] == [2]
        ann.step(-1)  # nucleus 1 has a point: 'e' is refused
        ann.mark_empty()
        assert ann.session()["nuclei_empty"] == [2]
    finally:
        ann.viewer.close()
    saved = pd.read_csv(ann.out / "nucleus_1.csv")
    assert saved.source.tolist() == ["added"]
    assert '"proposals_shown": false' in (ann.out / "annotation_session.json").read_text()
    from focicounter.annotations import load_annotations
    gt = load_annotations(ann.out)
    assert gt.attrs["nuclei"] == [1, 2] and len(gt) == 1
