"""Nuclei the user excluded because their outline is wrong (merged, split, cut, debris ...).

One table per analysis, ``review/excluded_nuclei.csv`` (nucleus_uid, reason, source). It is written
by the segmentation review window (``focicounter review``) and by the counting window's
"bad outline" button, and it is used by every later stage:

* ``sample`` never draws an excluded nucleus;
* ``calibrate`` ignores the hand count of an excluded nucleus;
* ``count`` keeps excluded nuclei in the Advanced sheet (flagged) but leaves them out of the
  per-nucleus results, the group summary and the Prism tables.

Re-running ``segment`` renumbers the nuclei, so it deletes the table.

``suspicious`` suggests nuclei worth a look (it never excludes anything by itself).
"""

from __future__ import annotations

import pandas as pd

from .analysis import Analysis

TABLE = ("review", "excluded_nuclei.csv")
COLUMNS = ["nucleus_uid", "reason", "source"]


def load(a: Analysis) -> pd.DataFrame:
    path = a.root.joinpath(*TABLE)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype=str).fillna("")


def excluded_ids(a: Analysis) -> set[str]:
    return set(load(a)["nucleus_uid"])


def _write(a: Analysis, df: pd.DataFrame) -> None:
    df[COLUMNS].sort_values("nucleus_uid").to_csv(a.path(*TABLE), index=False)


def add(a: Analysis, nucleus_uid: str, reason: str = "bad outline", source: str = "review") -> None:
    df = load(a)
    df = df[df["nucleus_uid"] != nucleus_uid]
    row = pd.DataFrame([{"nucleus_uid": nucleus_uid, "reason": reason, "source": source}])
    _write(a, pd.concat([df, row], ignore_index=True))


def remove(a: Analysis, nucleus_uid: str) -> None:
    df = load(a)
    if nucleus_uid in set(df["nucleus_uid"]):
        _write(a, df[df["nucleus_uid"] != nucleus_uid])


def clear(a: Analysis) -> None:
    a.root.joinpath(*TABLE).unlink(missing_ok=True)


def suspicious(nuclei: pd.DataFrame, big: float = 1.8, small: float = 0.45,
               min_solidity: float = 0.9) -> pd.Series:
    """Plain-language reason per nucleus that looks odd ('' = looks fine), indexed like ``nuclei``.

    Size is judged against the median nucleus of the same field (fields can differ in cell type
    or magnification); an irregular outline (low solidity) often means two nuclei merged.
    """
    med = nuclei.groupby("field_id")["area_um2"].transform("median")
    ratio = nuclei["area_um2"] / med
    reason = pd.Series("", index=nuclei.index, dtype=object)
    reason[nuclei["solidity"] < min_solidity] = "irregular outline (two nuclei merged?)"
    reason[ratio > big] = "unusually large (two nuclei merged?)"
    reason[ratio < small] = "unusually small (fragment or debris?)"
    return reason
