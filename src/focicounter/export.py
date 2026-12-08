"""Excel export (``results.xlsx``).

Sheets:
  Info            analysis name, instructions, settings summary, calibration quality
  Simple          one row per nucleus x channel: group, field, nucleus, n_foci
  Group summary   per group x channel: nuclei, fields, mean/SD/SEM/median/IQR, mean of field means
  Prism <ch>      one column per group of per-nucleus counts (paste into a Prism column table)
  Advanced        per-nucleus morphology + intensities + foci metrics (wide), incl. excluded nuclei
  Excluded        nuclei the user excluded (bad outlines) and why; they are in no other result sheet
  Foci            one row per focus (skipped if it would exceed Excel's row limit)
  Calibration     hand vs pipeline counts for the calibration sample
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from .analysis import Analysis

EXCEL_MAX_ROWS = 1_048_575


def group_summary(per_nuc: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics per group and channel.

    ``mean_of_field_means`` treats each field (image) as one unit: closer to the experimental
    unit than pooling nuclei, which over-states n. True replicates are separate experiments.
    """
    g = per_nuc.groupby(["group", "channel"])["n_foci"]
    out = pd.DataFrame({
        "n_nuclei": g.size(), "n_fields": per_nuc.groupby(["group", "channel"])["field_id"].nunique(),
        "mean": g.mean(), "sd": g.std(), "sem": g.sem(), "median": g.median(),
        "q1": g.quantile(0.25), "q3": g.quantile(0.75), "min": g.min(), "max": g.max(),
    })
    fm = per_nuc.groupby(["group", "channel", "field_id"])["n_foci"].mean().groupby(["group", "channel"])
    out["mean_of_field_means"] = fm.mean()
    out["sd_of_field_means"] = fm.std()
    return out.reset_index()


def prism_table(per_nuc: pd.DataFrame, channel: str) -> pd.DataFrame:
    """Column table: one column per group, rows = nuclei (different lengths padded with blanks)."""
    sub = per_nuc[per_nuc["channel"] == channel]
    cols = {g: d["n_foci"].reset_index(drop=True) for g, d in sub.groupby("group", sort=True)}
    return pd.DataFrame(cols)


def info_table(a: Analysis) -> pd.DataFrame:
    m = a.meta
    cal = a.stage("calibrate")
    rows = [("analysis", m.name), ("created", m.created), ("instructions", m.instructions),
            ("input folder", m.input_dir), ("fields", len(m.fields)), ("groups", ", ".join(m.groups)),
            ("nuclear channel", str(m.settings.channels.nuclear)),
            ("foci channels", ", ".join(map(str, m.settings.channels.foci))),
            ("detector", yaml.safe_dump(m.settings.detector.model_dump(mode="json"), sort_keys=False))]
    if cal is None:
        rows.append(("calibration", "NOT CALIBRATED (dry run): do not use these counts for conclusions"))
    else:
        d = cal.model_dump()
        rows += [("calibration winner", str(d.get("winner"))), ("calibration in-sample", str(d.get("in_sample"))),
                 ("calibration cross-validated", str(d.get("cross_validated"))),
                 ("calibration reliable", str(d.get("reliable")))]
    rows.append(("software", ", ".join(f"{k} {v}" for k, v in m.software.items())))
    return pd.DataFrame(rows, columns=["item", "value"])


def write_excel(a: Analysis, nuclei: pd.DataFrame, per_nuc: pd.DataFrame, foci: pd.DataFrame) -> Path:
    path = a.path("results.xlsx")
    if "excluded" not in per_nuc:
        per_nuc = per_nuc.assign(excluded=False, exclude_reason="")
    kept = per_nuc[~per_nuc["excluded"]]
    simple = kept[["group", "field_id", "nucleus", "nucleus_uid", "channel", "n_foci", "pan_nuclear"]]
    flags = per_nuc.drop_duplicates("nucleus_uid").set_index("nucleus_uid")[["excluded", "exclude_reason"]]
    drop = ["field_id", "group", "nucleus", "excluded", "exclude_reason"]
    wide = per_nuc.drop(columns=drop).pivot(index="nucleus_uid", columns="channel")
    wide.columns = [f"{ch}_{col}" for col, ch in wide.columns]
    advanced = nuclei.merge(flags.reset_index(), on="nucleus_uid", how="left")
    advanced = advanced.merge(wide.reset_index(), on="nucleus_uid", how="left")
    excluded = flags[flags["excluded"]].reset_index()[["nucleus_uid", "exclude_reason"]]

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        sheets = {"Info": info_table(a), "Simple": simple, "Group summary": group_summary(kept)}
        for ch in kept["channel"].unique():
            sheets[f"Prism {ch}"[:31]] = prism_table(kept, ch)
        sheets["Advanced"] = advanced
        if len(excluded):
            sheets["Excluded"] = excluded
        if len(foci) < EXCEL_MAX_ROWS:
            sheets["Foci"] = foci[~foci["nucleus_uid"].isin(set(excluded["nucleus_uid"]))]
        cal_path = a.root / "calibration" / "agreement.csv"
        if a.stage("calibrate") is not None and cal_path.exists():
            sheets["Calibration"] = pd.read_csv(cal_path)
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            _tidy(xw.sheets[name], df)
    return path


def _tidy(ws, df: pd.DataFrame) -> None:
    """Freeze the header row and size columns to their content (capped)."""
    ws.freeze_panes = "A2"
    for i, col in enumerate(df.columns, 1):
        sample = [str(col)] + [str(v) for v in df[col].head(200)]
        width = min(60, max(len(s) for s in sample) + 2)
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
