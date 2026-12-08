"""Score a pipeline run against point annotations.

Usage: python scripts/evaluate.py --run outputs/<run_id> --annotations data/annotations/<image_stem>
                                  [--radius-um 0.5] [--channel GFP]

Writes <run>/evaluation.csv (one row per annotated nucleus + a 'pooled' row) and prints a summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from focicounter.annotations import load_annotations
from focicounter.metrics import evaluate_by_nucleus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--radius-um", type=float, default=0.5)
    ap.add_argument("--channel", default=None)
    ap.add_argument("--out", default=None, help="CSV path (default <run>/evaluation.csv)")
    a = ap.parse_args()

    run = Path(a.run)
    pred = pd.read_csv(run / "foci.csv")
    if "channel" in pred:
        ch = a.channel or str(pred["channel"].iloc[0]) if len(pred) else a.channel
        pred = pred[pred["channel"].astype(str) == str(ch)]
    gt = load_annotations(a.annotations)
    nuclei = gt.attrs["nuclei"]
    if not nuclei:
        raise SystemExit(f"no annotated nuclei found in {a.annotations}")

    res = evaluate_by_nucleus(pred, gt, nuclei, a.radius_um)
    res.insert(0, "run_id", run.name)
    out = Path(a.out) if a.out else run / "evaluation.csv"
    res.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    print(res.drop(columns="run_id").round(3).to_string(index=False))
    p = res.iloc[-1]
    print(f"\n{run.name}: {len(nuclei)} nuclei, match radius {a.radius_um} µm -> "
          f"P={p.precision:.3f} R={p.recall:.3f} F1={p.f1:.3f}, "
          f"total count error {int(p.count_error):+d}, mean |count error| {p.abs_count_error:.2f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
