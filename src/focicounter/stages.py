"""The analysis stages, each reading/writing only inside the analysis folder.

    segment   -> masks/nuclei/*.tif, tables/nuclei.csv            (stage 3)
    (optional: user excludes badly outlined nuclei: `focicounter review` -> review/)
    sample    -> calibration/sample.csv, manual_counts.csv        (stage 4)
    (user hand-counts: `focicounter annotate` or by typing into manual_counts.csv)
    calibrate -> calibration/report.csv, frozen detector settings (stage 5)
    count     -> masks/foci/*.tif, tables/foci.csv, results.xlsx  (stage 6)

Re-running a stage invalidates the stages after it. Each stage records a fingerprint of the
settings it depends on; later stages refuse to run on stale outputs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
import tifffile

from . import exclusions
from .analysis import Analysis
from .calibration import candidates, describe, run_calibration
from .config import COUNT_KEYS, SEGMENTATION_KEYS
from .foci import count_per_nucleus, detect, spotiflow_candidates
from .imaging import FieldImage, load_field
from .morphology import channel_means
from .nuclei import run_cellpose, segment_nuclei
from .sampling import draw_sample, extend_sample

log = logging.getLogger("focicounter")
NUCLEI_TABLE = ("tables", "nuclei.csv")
SAMPLE_TABLE = ("calibration", "sample.csv")
MANUAL_TABLE = ("calibration", "manual_counts.csv")


def uid(field_id: str, nucleus: int) -> str:
    """Analysis-wide nucleus ID, e.g. 'WT__img01#7' (nucleus 7 of field WT__img01)."""
    return f"{field_id}#{int(nucleus)}"


def save_mask(path, labels: np.ndarray) -> None:
    dtype = np.uint16 if labels.max() < 2**16 else np.uint32
    tifffile.imwrite(path, labels.astype(dtype), compression="zlib")


def load_mask(path) -> np.ndarray:
    return tifffile.imread(path).astype(np.int32)


# ---- stage 3: nucleus segmentation ---------------------------------------------------------------

def segment(a: Analysis, segmenter: Callable = run_cellpose) -> pd.DataFrame:
    a.verify_inputs()
    s = a.settings
    tables = []
    for i, fov in enumerate(a.meta.fields, 1):
        img = load_field(fov, s)
        nuc_name = img.name(s.channels.nuclear)
        labels, df, info = segment_nuclei(img.channel(s.channels.nuclear), img.pixel_size_um,
                                          segmenter=segmenter, nuclear_name=nuc_name,
                                          **s.segmentation.model_dump())
        save_mask(a.nuclei_mask(fov.field_id), labels)
        for key in s.channels.foci:
            df = df.merge(channel_means(labels, img.channel(key), img.name(key)), on="nucleus")
        df.insert(0, "nucleus_uid", [uid(fov.field_id, n) for n in df["nucleus"]])
        df.insert(1, "field_id", fov.field_id)
        df.insert(2, "group", fov.group)
        tables.append(df)
        _qc_overlay(a, fov.field_id, img, nuc_name, labels, None, "segmentation")
        log.info("[%d/%d] %s: %d nuclei (%d before filters)", i, len(a.meta.fields), fov.field_id,
                 info["n_kept"], info["n_raw"])
    nuclei = pd.concat(tables, ignore_index=True)
    nuclei.to_csv(a.path(*NUCLEI_TABLE), index=False)
    exclusions.clear(a)  # nucleus numbers changed: old exclusions no longer apply
    a.invalidate("review", "sample", "calibrate", "count")
    a.record_stage("segment", n_nuclei=len(nuclei), n_fields=len(a.meta.fields),
                   fingerprint=s.fingerprint(SEGMENTATION_KEYS))
    return nuclei


def _segmented_nuclei(a: Analysis) -> pd.DataFrame:
    rec = a.require("segment")
    if rec.fingerprint != a.settings.fingerprint(SEGMENTATION_KEYS):  # type: ignore[attr-defined]
        raise RuntimeError("segmentation settings changed since `segment` ran: run `segment` again")
    return pd.read_csv(a.path(*NUCLEI_TABLE))


def _usable_nuclei(a: Analysis) -> pd.DataFrame:
    """Segmented nuclei minus the ones the user excluded (bad outlines)."""
    nuclei = _segmented_nuclei(a)
    return nuclei[~nuclei["nucleus_uid"].isin(exclusions.excluded_ids(a))]


# ---- stage 4: calibration sample -----------------------------------------------------------------

SAMPLE_COLUMNS = ["order", "nucleus_uid", "field_id", "group", "nucleus", "centroid_y_um", "centroid_x_um"]


def sample(a: Analysis, force: bool = False, add: int = 0) -> pd.DataFrame:
    """Draw the calibration sample, or with ``add`` > 0 extend the existing one (counts are kept).

    Nuclei the user excluded (``focicounter review``) are never drawn.
    """
    nuclei = _usable_nuclei(a)
    manual_path = a.path(*MANUAL_TABLE)
    if add > 0:
        return _extend(a, nuclei, add)
    if manual_path.exists() and not force:
        existing = pd.read_csv(manual_path)
        if existing["manual_count"].notna().any():
            raise FileExistsError(f"{manual_path} already has hand counts; use --force to discard them")
    smp = draw_sample(nuclei, a.settings.sampling)
    smp[SAMPLE_COLUMNS].to_csv(a.path(*SAMPLE_TABLE), index=False)
    # Blind template: no group / file names, only the presentation order and the ID.
    pd.DataFrame({"order": smp["order"], "nucleus_uid": smp["nucleus_uid"], "manual_count": pd.NA,
                  "exclude": pd.NA, "note": pd.NA}).to_csv(manual_path, index=False)
    _sample_gallery(a, smp)
    a.invalidate("calibrate", "count")
    a.record_stage("sample", n_nuclei=len(smp), n_fields=int(smp["field_id"].nunique()),
                   groups=sorted(smp["group"].unique().tolist()), seed=a.settings.sampling.seed)
    return smp


def add_to_sample(a: Analysis, n: int, group: str | None = None) -> pd.DataFrame:
    """Add ``n`` nuclei to the sample (only from ``group`` if given); returns the new rows."""
    before = len(pd.read_csv(a.path(*SAMPLE_TABLE)))
    smp = _extend(a, _usable_nuclei(a), n, group=group)
    return smp.iloc[before:]


def _extend(a: Analysis, nuclei: pd.DataFrame, add: int, group: str | None = None) -> pd.DataFrame:
    a.require("sample")
    old = pd.read_csv(a.path(*SAMPLE_TABLE))
    if group is not None:
        nuclei = nuclei[nuclei["group"] == group]
    new = extend_sample(nuclei, old, add, a.settings.sampling.seed)
    smp = pd.concat([old, new[SAMPLE_COLUMNS]], ignore_index=True)
    smp.to_csv(a.path(*SAMPLE_TABLE), index=False)
    manual = pd.read_csv(a.path(*MANUAL_TABLE))
    blank = pd.DataFrame({"order": new["order"], "nucleus_uid": new["nucleus_uid"], "manual_count": pd.NA,
                          "exclude": pd.NA, "note": pd.NA})
    pd.concat([manual, blank], ignore_index=True).to_csv(a.path(*MANUAL_TABLE), index=False)
    _sample_gallery(a, smp)
    a.invalidate("calibrate", "count")
    a.record_stage("sample", n_nuclei=len(smp), n_fields=int(smp["field_id"].nunique()),
                   groups=sorted(smp["group"].unique().tolist()), seed=a.settings.sampling.seed, extended_by=len(new))
    return smp


def is_excluded(manual: pd.DataFrame) -> pd.Series:
    """Rows of manual_counts.csv whose ``exclude`` cell holds any text."""
    return manual["exclude"].notna() & (manual["exclude"].astype(str).str.strip() != "")


def read_manual_counts(a: Analysis) -> pd.Series:
    """Hand counts indexed by nucleus_uid; rows with ``exclude`` set, or nuclei excluded in the
    segmentation review, are dropped."""
    a.require("sample")
    df = pd.read_csv(a.path(*MANUAL_TABLE))
    df = df[~is_excluded(df) & ~df["nucleus_uid"].isin(exclusions.excluded_ids(a))]
    missing = df[df["manual_count"].isna()]
    if len(missing):
        raise ValueError(f"{len(missing)} sampled nuclei have no hand count yet (order "
                         f"{missing['order'].tolist()}); count them or set 'exclude'")
    counts = pd.to_numeric(df["manual_count"], errors="raise")
    if (counts < 0).any() or (counts != counts.round()).any():
        raise ValueError("hand counts must be whole numbers >= 0")
    return pd.Series(counts.astype(int).to_numpy(), index=df["nucleus_uid"].to_numpy(), name="manual")


# ---- stage 5: calibration ------------------------------------------------------------------------

def calibrate(a: Analysis) -> dict:
    _segmented_nuclei(a)
    s = a.settings
    manual = read_manual_counts(a)
    if len(manual) < 5:
        raise ValueError(f"only {len(manual)} usable hand counts; need at least 5 (10+ recommended)")
    smp = pd.read_csv(a.path(*SAMPLE_TABLE)).set_index("nucleus_uid").loc[manual.index]
    cands = candidates(s.detector, s.calibration)
    channel = s.channels.foci[0]
    # Spotiflow runs once per field and contrast mode, at the lowest threshold any candidate needs;
    # thresholds and the brightness filter are then applied to those points for free.
    sf_modes: dict[str, float | None] = {}
    for d in cands:
        if d.method == "spotiflow":
            t = d.spotiflow.prob_threshold
            prev = sf_modes.get(d.spotiflow.normalize, t)
            sf_modes[d.spotiflow.normalize] = None if t is None or prev is None else min(t, prev)

    counts = pd.DataFrame(index=manual.index, columns=range(len(cands)), dtype=float)
    for fid, rows in smp.groupby("field_id"):
        img = load_field(a.field(str(fid)), s)
        labels = load_mask(a.nuclei_mask(str(fid)))
        image = img.channel(channel)
        nuclei = rows["nucleus"].astype(int).tolist()
        points = {}
        for mode, thr in sf_modes.items():
            det0 = s.detector.model_copy(deep=True)
            det0.spotiflow.normalize = mode
            points[mode], _ = spotiflow_candidates(image, labels, img.pixel_size_um, det0,
                                                   min_threshold=thr, nuclei=nuclei)
        for ci, det in enumerate(cands):
            got = count_per_nucleus(image, labels, img.pixel_size_um, det, nuclei,
                                    points[det.spotiflow.normalize] if det.method == "spotiflow" else None)
            for u, n in zip(rows.index, nuclei):
                counts.loc[u, ci] = got[n]
        log.info("calibration counts done for %s (%d nuclei x %d candidates)", fid, len(nuclei), len(cands))

    res = run_calibration(counts.astype(int), manual, smp["field_id"], cands, s.calibration)
    res["table"].to_csv(a.path("calibration", "report.csv"), index=False)
    if len(res["oof"]):
        res["oof"].to_csv(a.path("calibration", "cross_validation.csv"), index=False)
    final = counts[res["winner"]].astype(int)
    pd.DataFrame({"nucleus_uid": manual.index, "manual": manual.to_numpy(), "auto": final.to_numpy()}) \
        .to_csv(a.path("calibration", "agreement.csv"), index=False)
    _agreement_plot(a, manual.to_numpy(), final.to_numpy(), res)

    a.meta.settings.detector = res["detector"]  # freeze the winner into the settings
    a.invalidate("count")
    a.record_stage("calibrate", channel=str(channel), n_nuclei=len(manual),
                   winner=describe(res["detector"], s.calibration),
                   in_sample=_clean(res["in_sample"]), cross_validated=_clean(res["cv"]),
                   reliable=res["reliable"], n_candidates=len(cands),
                   fingerprint=a.settings.fingerprint(COUNT_KEYS))
    if not res["reliable"]:
        log.warning("cross-validated %s below %.2f (or not computable): inspect calibration/ before "
                    "trusting the counts", s.calibration.objective, s.calibration.min_cv_score)
    return res


def _clean(d: dict | None) -> dict | None:
    if d is None:
        return None
    return {k: int(v) if k == "n" else (round(float(v), 4) if isinstance(v, float) else v) for k, v in d.items()}


# ---- stage 6: count everything + export ----------------------------------------------------------

def count(a: Analysis, allow_uncalibrated: bool = False) -> pd.DataFrame:
    from .export import write_excel

    nuclei = _segmented_nuclei(a)
    s = a.settings
    cal = a.stage("calibrate")
    if cal is None and not allow_uncalibrated:
        raise RuntimeError("not calibrated: run `calibrate` first (or pass --uncalibrated for a dry run)")
    if cal is not None and cal.fingerprint != s.fingerprint(COUNT_KEYS):  # type: ignore[attr-defined]
        raise RuntimeError("settings changed after calibration: re-run `calibrate` (or restore them)")
    a.verify_inputs()

    foci_tables, summaries = [], []
    for i, fov in enumerate(a.meta.fields, 1):
        img = load_field(fov, s)
        labels = load_mask(a.nuclei_mask(fov.field_id))
        for key in s.channels.foci:
            ch = img.name(key)
            foci, nsum, flab, _ = detect(img.channel(key), labels, img.pixel_size_um, s.detector)
            save_mask(a.foci_mask(fov.field_id, ch), flab)
            for df in (foci, nsum):
                df.insert(0, "nucleus_uid", [uid(fov.field_id, n) for n in df["nucleus"]])
                df.insert(1, "channel", ch)
            foci_tables.append(foci)
            summaries.append(nsum)
            _qc_overlay(a, fov.field_id, img, ch, labels, foci, "foci")
        log.info("[%d/%d] %s counted", i, len(a.meta.fields), fov.field_id)

    foci_df = pd.concat(foci_tables, ignore_index=True)
    per_nuc = pd.concat(summaries, ignore_index=True).drop(columns="nucleus")
    per_nuc = nuclei[["nucleus_uid", "field_id", "group", "nucleus"]].merge(per_nuc, on="nucleus_uid")
    excl = exclusions.load(a).set_index("nucleus_uid")["reason"]
    per_nuc["excluded"] = per_nuc["nucleus_uid"].isin(excl.index)
    per_nuc["exclude_reason"] = per_nuc["nucleus_uid"].map(excl).fillna("")
    foci_df.to_csv(a.path("tables", "foci.csv"), index=False)
    per_nuc.to_csv(a.path("tables", "nuclei_foci.csv"), index=False)
    xlsx = write_excel(a, nuclei, per_nuc, foci_df)
    n_excl = int(nuclei["nucleus_uid"].isin(excl.index).sum())
    a.record_stage("count", calibrated=cal is not None, n_nuclei=int(nuclei.shape[0]) - n_excl,
                   n_excluded=n_excl, n_foci=int((~foci_df["nucleus_uid"].isin(excl.index)).sum()),
                   excel=str(xlsx.relative_to(a.root)), fingerprint=s.fingerprint(COUNT_KEYS))
    return per_nuc


# ---- QC images -----------------------------------------------------------------------------------

def _qc_overlay(a: Analysis, field_id: str, img: FieldImage, channel: str, labels, foci, kind: str) -> None:
    from .viz import overlay_full

    empty = pd.DataFrame(columns=["centroid_x_px", "centroid_y_px"])
    overlay_full(img.channel(channel), labels, empty if foci is None else foci,
                 a.path("qc", kind, f"{field_id}__{channel}.png"), title=f"{field_id} {channel}")


def _sample_gallery(a: Analysis, smp: pd.DataFrame) -> None:
    from .viz import crop_nucleus, sample_gallery

    s = a.settings
    crops = []
    for fid, rows in smp.groupby("field_id"):
        img = load_field(a.field(str(fid)), s)
        labels = load_mask(a.nuclei_mask(str(fid)))
        for _, r in rows.iterrows():
            crop, m = crop_nucleus(img.channel(s.channels.foci[0]), labels, int(r["nucleus"]))
            crops.append((int(r["order"]), crop, m))
    sample_gallery(sorted(crops, key=lambda c: c[0]), a.path("calibration", "sample_gallery.png"))


def _agreement_plot(a: Analysis, manual, auto, res) -> None:
    from .viz import agreement_plot

    agreement_plot(manual, auto, res, a.path("calibration", "agreement.png"))
