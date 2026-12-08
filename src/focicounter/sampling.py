"""Calibration sample: which nuclei the user hand-counts.

Rules (all from ``settings.sampling``):
1. at least ``min_fields`` different fields (or all fields, if fewer exist);
2. every group represented by at least ``min_per_group`` nuclei;
3. ``n_nuclei`` in total, otherwise uniformly random;
4. reproducible: the same seed and nuclei table always give the same sample;
5. blind: the presentation order is shuffled and the annotator is not shown group/file names.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import Sampling


def draw_sample(nuclei: pd.DataFrame, cfg: Sampling) -> pd.DataFrame:
    """``nuclei`` needs columns nucleus_uid, field_id, group. Returns the sampled rows + ``order``."""
    rng = np.random.default_rng(cfg.seed)
    nuc = nuclei.sort_values("nucleus_uid").reset_index(drop=True)  # input order must not matter
    if nuc.empty:
        raise ValueError("no nuclei to sample from: run segmentation first")
    fields = nuc.drop_duplicates("field_id")[["field_id", "group"]].sort_values("field_id")

    # 1+2. fields: one random field per group first, then random extra fields up to min_fields
    chosen: list[str] = []
    for _, g in fields.groupby("group", sort=True):
        chosen.append(str(rng.choice(g["field_id"].to_numpy())))
    rest = [f for f in fields["field_id"] if f not in chosen]
    rng.shuffle(rest)
    while len(chosen) < cfg.min_fields and rest:
        chosen.append(rest.pop())
    if len(chosen) < cfg.min_fields:
        warnings.warn(f"only {len(chosen)} fields available (min_fields={cfg.min_fields})", stacklevel=2)

    pool = nuc[nuc["field_id"].isin(chosen)]
    picked: list[int] = []

    def take(candidates: pd.Index, k: int) -> None:
        free = [i for i in candidates if i not in picked]
        k = min(k, len(free))
        if k > 0:
            picked.extend(int(i) for i in rng.choice(free, size=k, replace=False))

    # one nucleus per chosen field (guarantees field coverage)
    for fid in chosen:
        take(pool.index[pool["field_id"] == fid], 1)
    # top up each group to min_per_group
    for _, g in pool.groupby("group", sort=True):
        have = sum(i in picked for i in g.index)
        take(g.index, cfg.min_per_group - have)
    # fill the rest uniformly at random
    take(pool.index, cfg.n_nuclei - len(picked))
    if len(picked) < cfg.n_nuclei:
        warnings.warn(f"only {len(picked)} nuclei available in the chosen fields", stacklevel=2)

    out = nuc.loc[picked].copy()
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)  # blind presentation order
    out.insert(0, "order", np.arange(1, len(out) + 1))
    return out


def extend_sample(nuclei: pd.DataFrame, existing: pd.DataFrame, n_more: int, seed: int) -> pd.DataFrame:
    """Add ``n_more`` nuclei to an existing sample without touching it (hand counts are kept).

    New nuclei are drawn group by group in turn (so every group gains about equally), at random
    among nuclei not yet sampled. Reproducible: the seed is offset by the current sample size.
    Returns only the new rows, with ``order`` continuing after the existing sample.
    """
    rng = np.random.default_rng(seed + 1000 + len(existing))
    pool = nuclei[~nuclei["nucleus_uid"].isin(existing["nucleus_uid"])].sort_values("nucleus_uid")
    by_group = {g: list(rng.permutation(d.index.to_numpy())) for g, d in pool.groupby("group", sort=True)}
    picked: list[int] = []
    while len(picked) < n_more and any(by_group.values()):
        for g in sorted(by_group):
            if by_group[g] and len(picked) < n_more:
                picked.append(int(by_group[g].pop()))
    if len(picked) < n_more:
        warnings.warn(f"only {len(picked)} unsampled nuclei left", stacklevel=2)
    out = pool.loc[picked]
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    out.insert(0, "order", np.arange(len(existing) + 1, len(existing) + 1 + len(out)))
    return out
