"""Demo data set (`focicounter demo`) and `focicounter list`."""

from __future__ import annotations

import pandas as pd
import pytest
import tifffile
from conftest import fake_segmenter

from focicounter import stages
from focicounter.analysis import create_analysis
from focicounter.cli import main
from focicounter.config import load_settings
from focicounter.demo import FIELDS_PER_GROUP, GROUPS, check, fill_true_counts, make_demo, truth_per_nucleus


def test_demo_is_deterministic_and_has_truth(tmp_path):
    a, b = make_demo(tmp_path / "a", seed=3), make_demo(tmp_path / "b", seed=3)
    files = sorted(p.relative_to(a).as_posix() for p in a.rglob("*.ome.tif"))
    assert len(files) == len(GROUPS) * FIELDS_PER_GROUP
    assert all((tifffile.imread(a / f) == tifffile.imread(b / f)).all() for f in files)
    truth = pd.read_csv(a / "truth.csv")
    means = truth.groupby("group")["true_foci"].mean()
    assert means["Irradiated"] > 3 * means["Control"]          # the groups differ clearly
    assert truth.groupby("file").size().between(4, 8).all()    # several nuclei per image
    with pytest.raises(FileExistsError):
        make_demo(a)


def test_demo_runs_through_the_workflow(tmp_path):
    src = make_demo(tmp_path / "demo")
    s = load_settings(None, ["channels.nuclear=DAPI", 'channels.foci=["53BP1"]', "sampling.n_nuclei=6",
                             "sampling.min_fields=3"])
    a = create_analysis(src, "demo", s, root=tmp_path / "analyses", hash_inputs=False)
    assert sorted(a.meta.groups) == sorted(GROUPS)
    nuclei = stages.segment(a, segmenter=fake_segmenter)
    truth = pd.read_csv(src / "truth.csv")
    assert len(nuclei) == len(truth)                  # every synthetic nucleus is found, no extras
    per_nuc = stages.count(a, allow_uncalibrated=True)
    got = per_nuc.groupby("group")["n_foci"].mean()
    assert got["Irradiated"] > got["Control"] + 3     # even uncalibrated, the effect is visible


def test_list_and_demo_cli(tmp_path, capsys):
    assert main(["demo", str(tmp_path / "d")]) == 0
    assert "focicounter init" in capsys.readouterr().out
    assert main(["list", str(tmp_path / "nothing")]) == 0
    assert "No analyses found" in capsys.readouterr().out
    assert main(["init", str(tmp_path / "d"), "--name", "x", "--root", str(tmp_path / "an"),
                 "--nuclear", "DAPI", "--foci", "53BP1", "--no-hash"]) == 0
    capsys.readouterr()
    assert main(["list", str(tmp_path / "an")]) == 0
    out = capsys.readouterr().out
    assert "x  (created" in out and "NEXT STEP:" in out


def test_demo_fill_and_check(tmp_path, capsys):
    src = make_demo(tmp_path / "demo")
    s = load_settings(None, ["channels.nuclear=DAPI", 'channels.foci=["53BP1"]', "sampling.n_nuclei=6",
                             "sampling.min_fields=3"])
    a = create_analysis(src, "demo", s, root=tmp_path / "analyses", hash_inputs=False)
    stages.segment(a, segmenter=fake_segmenter)
    truth = truth_per_nucleus(a)
    assert len(truth) == len(pd.read_csv(src / "truth.csv"))   # every nucleus matched to its truth
    stages.sample(a)
    path = a.path(*stages.MANUAL_TABLE)
    m = pd.read_csv(path)
    m.loc[0, "manual_count"] = 99                                # a count the user typed is kept
    m.to_csv(path, index=False)
    assert main(["demo-fill", str(a.root)]) == 0
    m = pd.read_csv(path)
    assert m.loc[0, "manual_count"] == 99 and m["manual_count"].notna().all()
    assert (m.loc[1:, "manual_count"].to_numpy() == truth.reindex(m.loc[1:, "nucleus_uid"]).to_numpy()).all()
    assert (m.loc[1:, "note"] == "demo: true count").all()

    stages.count(a, allow_uncalibrated=True)
    capsys.readouterr()
    assert main(["demo-check", str(a.root)]) == 0
    out = capsys.readouterr().out
    assert "DEMO CHECK" in out and "Control: true mean" in out and "Irradiated: true mean" in out
    res = check(a)
    assert res["n"] == len(truth)


def test_demo_fill_refuses_real_data(experiment, tmp_path):
    folder, _ = experiment
    a = create_analysis(folder, "real", load_settings(None, []), root=tmp_path / "an", hash_inputs=False)
    stages.segment(a, segmenter=fake_segmenter)
    stages.sample(a)
    before = pd.read_csv(a.path(*stages.MANUAL_TABLE))
    with pytest.raises(ValueError, match="not a demo analysis"):
        fill_true_counts(a)
    assert main(["demo-fill", str(a.root)]) == 1
    pd.testing.assert_frame_equal(pd.read_csv(a.path(*stages.MANUAL_TABLE)), before)
