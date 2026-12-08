"""End-to-end workflow on synthetic data: init -> segment -> sample -> hand counts -> calibrate -> count."""

from __future__ import annotations

import pandas as pd
import pytest
import yaml
from conftest import fake_segmenter

from focicounter import stages
from focicounter.analysis import Analysis, create_analysis
from focicounter.config import Settings, load_settings


def _settings() -> Settings:
    return load_settings(None, [
        "segmentation.min_area_um2=50", "segmentation.drop_edge=false",
        "sampling.n_nuclei=10", "sampling.min_fields=5",
        "calibration.search={classical: {k: [3.0, 6.0, 50.0]}}",
    ])


def _fill_hand_counts(a: Analysis, truth: dict[str, list[int]]) -> None:
    manual = pd.read_csv(a.path(*stages.MANUAL_TABLE))
    smp = pd.read_csv(a.path(*stages.SAMPLE_TABLE)).set_index("nucleus_uid")
    manual["manual_count"] = [truth[smp.loc[u, "field_id"]][int(smp.loc[u, "nucleus"]) - 1]
                              for u in manual["nucleus_uid"]]
    manual.to_csv(a.path(*stages.MANUAL_TABLE), index=False)


def test_full_workflow(experiment, tmp_path):
    input_dir, truth = experiment
    a = create_analysis(input_dir, "demo run", _settings(), instructions="Count GFP foci; WT vs KO.",
                        root=tmp_path / "analyses")

    # stage 2: one metadata file with groups from sub-folders and verbatim instructions
    meta = yaml.safe_load(a.meta_path.read_text())
    assert a.root.name == "demo_run" and meta["instructions"] == "Count GFP foci; WT vs KO."
    assert sorted({f["group"] for f in meta["fields"]}) == ["KO", "WT"] and len(meta["fields"]) == 6
    assert all(f["sha256"] and f["pixel_size_um"] == pytest.approx(0.1) for f in meta["fields"])

    # stage 3: nuclei with stable reading-order IDs and morphology
    nuclei = stages.segment(a, segmenter=fake_segmenter)
    assert len(nuclei) == 18 and nuclei["nucleus_uid"].is_unique
    first = nuclei[nuclei.field_id == "KO__img0.ome"].sort_values("nucleus")
    assert first["centroid_x_um"].is_monotonic_increasing  # IDs follow reading order
    assert first["area_um2"].iloc[0] == pytest.approx(3.1416 * 8**2, rel=0.05)
    assert {"circularity", "solidity", "dapi_integrated", "gfp_mean"} <= set(nuclei.columns)
    assert a.nuclei_mask("KO__img0.ome").exists()

    # stage 4: sample rules
    smp = stages.sample(a)
    assert len(smp) == 10 and smp["field_id"].nunique() >= 5 and set(smp["group"]) == {"KO", "WT"}
    with pytest.raises(ValueError, match="no hand count"):
        stages.calibrate(a)
    _fill_hand_counts(a, truth)
    with pytest.raises(FileExistsError):  # never silently discard hand counts
        stages.sample(a)
    counted = pd.read_csv(a.path(*stages.MANUAL_TABLE))
    stages.sample(a, add=4)  # extend: old counts kept, 4 new blank rows
    grown = pd.read_csv(a.path(*stages.MANUAL_TABLE))
    assert len(grown) == 14 and grown.head(10)["manual_count"].tolist() == counted["manual_count"].tolist()
    assert grown.tail(4)["manual_count"].isna().all()
    _fill_hand_counts(a, truth)

    # stage 5: calibration picks the sensible k and freezes it
    res = stages.calibrate(Analysis(a.root))
    a = Analysis(a.root)
    assert a.settings.detector.method == "classical" and a.settings.detector.classical.k in (3.0, 6.0)
    assert res["in_sample"]["r2_identity"] > 0.9 and res["cv"] is not None
    assert (a.root / "calibration" / "agreement.png").exists()

    # stage 6: refuses edited settings, then counts everything and exports Excel
    a.meta.settings.detector.classical.k = 9.0
    with pytest.raises(RuntimeError, match="changed after calibration"):
        stages.count(a)
    a = Analysis(a.root)
    per_nuc = stages.count(a)
    got = per_nuc.set_index("nucleus_uid")["n_foci"]
    exp = {f"{fid}#{i + 1}": n for fid, counts in truth.items() for i, n in enumerate(counts)}
    assert sum(got[u] == n for u, n in exp.items()) >= 16  # >= 16 of 18 nuclei exactly right
    xlsx = pd.ExcelFile(a.root / "results.xlsx")
    assert {"Info", "Simple", "Group summary", "Prism GFP", "Advanced", "Foci", "Calibration"} <= set(xlsx.sheet_names)
    prism = xlsx.parse("Prism GFP")
    assert list(prism.columns) == ["KO", "WT"] and prism.notna().sum().tolist() == [9, 9]
    assert a.foci_mask("WT__img0.ome", "GFP").exists()
    assert Analysis(a.root).stage("count").calibrated is True


def test_count_requires_calibration(experiment, tmp_path):
    input_dir, _ = experiment
    a = create_analysis(input_dir, "x", _settings(), root=tmp_path / "an", hash_inputs=False)
    stages.segment(a, segmenter=fake_segmenter)
    with pytest.raises(RuntimeError, match="not calibrated"):
        stages.count(a)
    stages.count(a, allow_uncalibrated=True)
    info = pd.read_excel(a.root / "results.xlsx", sheet_name="Info")
    assert info["value"].astype(str).str.contains("NOT CALIBRATED").any()


def test_segment_settings_change_is_detected(experiment, tmp_path):
    input_dir, _ = experiment
    a = create_analysis(input_dir, "x", _settings(), root=tmp_path / "an", hash_inputs=False)
    stages.segment(a, segmenter=fake_segmenter)
    a.meta.settings.segmentation.min_area_um2 = 10
    with pytest.raises(RuntimeError, match="run `segment` again"):
        stages.sample(a)


def test_init_rejects_bad_channel_and_duplicate(experiment, tmp_path):
    input_dir, _ = experiment
    with pytest.raises(KeyError):
        create_analysis(input_dir, "x", load_settings(None, ["channels.foci=[RFP]"]), root=tmp_path / "an")
    create_analysis(input_dir, "x", _settings(), root=tmp_path / "an", hash_inputs=False)
    with pytest.raises(FileExistsError):
        create_analysis(input_dir, "x", _settings(), root=tmp_path / "an", hash_inputs=False)
