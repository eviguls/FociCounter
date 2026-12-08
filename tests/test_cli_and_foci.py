"""CLI wiring and the Spotiflow branch of the foci front-end (with fake points, no model needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from focicounter.cli import main
from focicounter.config import Detector
from focicounter.foci import count_per_nucleus, detect


def test_cli_init_and_status(experiment, tmp_path, capsys):
    input_dir, _ = experiment
    rc = main(["init", str(input_dir), "--name", "cli test", "--root", str(tmp_path / "an"), "--foci", "GFP",
               "--instructions", "keep this verbatim: 6 Gy, 1 h", "--set", "detector.classical.k=3.5", "--no-hash"])
    assert rc == 0
    meta = yaml.safe_load((tmp_path / "an" / "cli_test" / "analysis.yaml").read_text())
    assert meta["instructions"] == "keep this verbatim: 6 Gy, 1 h"
    assert meta["settings"]["detector"]["classical"]["k"] == 3.5 and meta["settings"]["channels"]["foci"] == ["GFP"]
    assert main(["status", str(tmp_path / "an" / "cli_test")]) == 0
    out = capsys.readouterr().out
    assert "segment    not run" in out and "NEXT STEP: find the nuclei: focicounter segment" in out
    assert main(["count", str(tmp_path / "an" / "cli_test")]) == 1  # clean error, no traceback
    assert "has not been run" in capsys.readouterr().err


def test_spotiflow_branch_uses_threshold():
    labels = np.zeros((60, 60), np.int32)
    labels[5:30, 5:30] = 1
    labels[35:58, 35:58] = 2
    img = np.random.default_rng(0).normal(100, 5, labels.shape)
    pts = pd.DataFrame({"y_px": [10.0, 20.0, 15.0, 40.0], "x_px": [10.0, 20.0, 25.0, 40.0],
                        "prob": [0.9, 0.6, 0.35, 0.8], "nucleus": [1, 1, 1, 2]})
    det = Detector(method="spotiflow")
    det.spotiflow.prob_threshold = 0.5
    assert count_per_nucleus(img, labels, 0.1, det, [1, 2], pts) == {1: 2, 2: 1}
    det.spotiflow.prob_threshold = 0.3
    assert count_per_nucleus(img, labels, 0.1, det, [1, 2], pts) == {1: 3, 2: 1}
    foci, nsum, flab, info = detect(img, labels, 0.1, det, points=pts)
    assert nsum.set_index("nucleus")["n_foci"].to_dict() == {1: 3, 2: 1} and info["prob_threshold"] == 0.3
    assert sorted(foci["prob"]) == [0.35, 0.6, 0.8, 0.9]


def test_doctor_reports_and_returns_status(capsys):
    from focicounter.doctor import run

    code = run(models=False)
    out = capsys.readouterr().out
    assert code in (0, 1) and "python:" in out and "numpy" in out
    assert ("ALL CHECKS PASSED" in out) == (code == 0)
