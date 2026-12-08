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
from focicounter.demo import FIELDS_PER_GROUP, GROUPS, make_demo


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
