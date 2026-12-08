"""Tune detector settings so automatic counts agree with the user's hand counts.

Procedure (deterministic, so the same inputs always give the same frozen settings):

1. Candidates = union of the per-method grids in ``settings.calibration.search``.
2. Count foci in every sampled nucleus with every candidate (Spotiflow runs once per field;
   thresholds are applied afterwards).
3. Score each candidate with ``agreement`` (objective: R² about y = x, or Lin's CCC).
4. Honest estimate: leave-one-field-out cross-validation. For each field, the selection is redone
   without that field's nuclei and the winner predicts them. The pooled out-of-fold score is what
   to expect on new nuclei; the in-sample score of the winner is optimistic.
5. Select the winner on all nuclei; within ``tolerance`` of the best, prefer the method listed
   first in ``search``, then lower MAE.
6. Freeze: the winner is written into the analysis settings and the settings fingerprint is
   recorded, so ``count`` refuses to run if anything count-relevant changes afterwards.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from .config import Calibration, Detector
from .metrics import agreement


def candidates(base: Detector, cal: Calibration) -> list[Detector]:
    """All detector settings to try (method-specific grids, base settings for everything else)."""
    out: list[Detector] = []
    for method, grid in cal.search.items():
        names = sorted(grid)
        for values in itertools.product(*(grid[n] for n in names)):
            d = base.model_copy(deep=True)
            d.method = method
            sub = getattr(d, method)
            for n, v in zip(names, values):
                setattr(sub, n, v)  # validate_assignment=True type-checks every value
            out.append(d)
    return out


def describe(d: Detector, cal: Calibration) -> dict[str, Any]:
    """The method + tuned parameters of a candidate (for tables and reports)."""
    sub = getattr(d, d.method)
    return {"method": d.method, **{n: getattr(sub, n) for n in sorted(cal.search.get(d.method, {}))}}


def score_all(counts: pd.DataFrame, manual: pd.Series, objective: str) -> pd.DataFrame:
    """One row of agreement metrics per candidate column of ``counts`` (rows = nuclei)."""
    m = manual.loc[counts.index]
    rows = [{"candidate": c, **agreement(m.to_numpy(), counts[c].to_numpy())} for c in counts.columns]
    df = pd.DataFrame(rows)
    df["objective"] = df[objective]
    return df


def select(scores: pd.DataFrame, methods: pd.Series, method_order: list[str], tolerance: float) -> int:
    """Winning candidate: best objective, ties (within tolerance) -> preferred method, lower MAE."""
    s = scores.assign(method=methods.loc[scores["candidate"]].to_numpy())
    s = s[np.isfinite(s["objective"])]
    if s.empty:
        raise ValueError("no candidate has a finite score (are all hand counts identical?)")
    tied = s[s["objective"] >= s["objective"].max() - tolerance].copy()
    tied["rank_method"] = tied["method"].map({m: i for i, m in enumerate(method_order)})
    tied = tied.sort_values(["rank_method", "mae", "objective", "candidate"],
                            ascending=[True, True, False, True])
    return int(tied["candidate"].iloc[0])


def cross_validate(counts: pd.DataFrame, manual: pd.Series, fields: pd.Series, methods: pd.Series,
                   cal: Calibration) -> tuple[dict[str, float] | None, pd.DataFrame]:
    """Leave-one-field-out CV. Returns (pooled metrics or None if < 2 fields, per-nucleus table)."""
    groups = fields.loc[counts.index]
    if groups.nunique() < 2:
        return None, pd.DataFrame()
    order = list(cal.search)
    rows = []
    for f in sorted(groups.unique()):
        train = groups.index[groups != f]
        test = groups.index[groups == f]
        sc = score_all(counts.loc[train], manual, cal.objective)
        if not np.isfinite(sc["objective"]).any():  # e.g. constant hand counts in training fields
            sc["objective"] = -sc["mae"]
        win = select(sc, methods, order, cal.tolerance)
        rows += [{"nucleus_uid": u, "field_id": f, "candidate": win, "manual": manual[u],
                  "auto": counts.loc[u, win]} for u in test]
    oof = pd.DataFrame(rows)
    return agreement(oof["manual"], oof["auto"]), oof


def run_calibration(counts: pd.DataFrame, manual: pd.Series, fields: pd.Series, cands: list[Detector],
                    cal: Calibration) -> dict[str, Any]:
    """Pure core of the calibrate stage (no I/O): scores, CV, winner."""
    methods = pd.Series({i: d.method for i, d in enumerate(cands)})
    scores = score_all(counts, manual, cal.objective)
    win = select(scores, methods, list(cal.search), cal.tolerance)
    cv, oof = cross_validate(counts, manual, fields, methods, cal)
    table = pd.concat([pd.DataFrame([describe(d, cal) for d in cands]), scores.drop(columns="candidate")],
                      axis=1)
    table.insert(0, "candidate", range(len(cands)))
    in_sample = scores.set_index("candidate").loc[win].drop("objective").to_dict()
    reliable = cv is not None and np.isfinite(cv[cal.objective]) and cv[cal.objective] >= cal.min_cv_score
    return {"winner": win, "detector": cands[win], "in_sample": in_sample, "cv": cv, "oof": oof,
            "table": table, "reliable": bool(reliable)}
