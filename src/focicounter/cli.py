"""Command-line interface: ``focicounter <command> ...`` (one command per workflow stage).

    focicounter init INPUT_DIR --name NAME [--nuclear DAPI] [--foci GFP] [--instructions TEXT]
    focicounter segment  ANALYSIS
    focicounter review   ANALYSIS            (optional: click away nuclei with a wrong outline)
    focicounter sample   ANALYSIS [--force | --add N]
    focicounter annotate ANALYSIS            (counting window; or type counts into manual_counts.csv)
    focicounter calibrate ANALYSIS
    focicounter count    ANALYSIS [--uncalibrated]
    focicounter status   ANALYSIS
    focicounter list     [ROOT]          (all analyses in a results folder + their next step)
    focicounter demo     OUT_DIR         (synthetic demo images with known foci counts)
    focicounter demo-fill  ANALYSIS      (demo only: true counts instead of hand counting)
    focicounter demo-check ANALYSIS      (demo only: final counts vs the true counts)
    focicounter inspect  IMAGE
    focicounter doctor   [--models]      (check this computer can run everything)

ANALYSIS is the analysis folder, e.g. analyses/2026-12-04_53bp1.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml


def _init(a: argparse.Namespace) -> None:
    from .analysis import create_analysis
    from .config import load_settings

    overrides = list(a.set)
    if a.nuclear is not None:
        overrides.append(f"channels.nuclear={a.nuclear}")
    if a.foci:
        overrides.append(f"channels.foci={json.dumps(a.foci)}")
    settings = load_settings(a.config, overrides)
    text = Path(a.instructions_file).read_text(encoding="utf-8") if a.instructions_file else (a.instructions or "")
    an = create_analysis(a.input_dir, a.name, settings, instructions=text, root=a.root, hash_inputs=not a.no_hash)
    groups = {g: sum(f.group == g for f in an.meta.fields) for g in an.meta.groups}
    print(f"created {an.meta_path}\n{len(an.meta.fields)} fields; groups: {groups}")


def _status(a: argparse.Namespace) -> None:
    from .analysis import Analysis

    an = Analysis(a.analysis)
    print(f"analysis {an.meta.name}: {len(an.meta.fields)} fields, groups {an.meta.groups}")
    for stage in ("segment", "review", "sample", "calibrate", "count"):
        rec = an.stage(stage)
        print(f"  {stage:<10} " + ("not run" if rec is None else yaml.safe_dump(rec.model_dump(), width=200,
                                                                                sort_keys=False).strip()
                                   .replace("\n", "\n" + " " * 13)))
    print(f"NEXT STEP: {next_step(an)}")


def next_step(an) -> str:
    """The next thing to do for this analysis, in plain words (also read by the Claude guide)."""
    import pandas as pd

    from .stages import MANUAL_TABLE, is_excluded

    if an.stage("segment") is None:
        return "find the nuclei: focicounter segment"
    if an.stage("sample") is None:
        return ("optional: check the nucleus outlines (focicounter review), then pick nuclei to "
                "hand-count: focicounter sample")
    manual = pd.read_csv(an.path(*MANUAL_TABLE))
    todo = int((manual["manual_count"].isna() & ~is_excluded(manual)).sum())
    usable = int((manual["manual_count"].notna() & ~is_excluded(manual)).sum())
    if todo:
        return f"hand-count {todo} more nuclei: focicounter annotate"
    if usable < 5:
        return f"only {usable} usable hand counts (5 needed, 10+ recommended): focicounter sample --add 5"
    if an.stage("calibrate") is None:
        return "tune the counting to your hand counts: focicounter calibrate"
    if not getattr(an.stage("calibrate"), "reliable", False):
        return ("calibration NOT reliable yet: hand-count more nuclei (focicounter sample --add 10, then "
                "annotate and calibrate again) before counting everything")
    if an.stage("count") is None:
        return "count every nucleus and make the Excel file: focicounter count"
    return f"done: results in {an.root / 'results.xlsx'}"


def _stage(name: str):
    def run(a: argparse.Namespace) -> None:
        from . import stages
        from .analysis import Analysis

        an = Analysis(a.analysis)
        if name == "segment":
            stages.segment(an)
        elif name == "sample":
            stages.sample(an, force=a.force, add=a.add)
            print(f"hand-count the nuclei in {an.root / 'calibration'} (focicounter annotate {an.root})")
        elif name == "calibrate":
            res = stages.calibrate(an)
            print(json.dumps({"winner": an.stage("calibrate").winner, "in_sample": res["in_sample"],  # type: ignore[union-attr]
                              "cross_validated": res["cv"], "reliable": res["reliable"]}, indent=2, default=str))
        elif name == "count":
            stages.count(an, allow_uncalibrated=a.uncalibrated)
            print(f"results: {an.root / 'results.xlsx'}")
    return run


def _annotate(a: argparse.Namespace) -> None:
    import napari

    from .counting import CountingSession, CountingWindow

    session = CountingSession(a.analysis, annotator=a.annotator)
    print("The counting window is open (it may take a few seconds to appear).")
    print("Everything is saved automatically; close the window when you are finished.")
    CountingWindow(session)
    napari.run()
    sm = session.summary()
    print(f"COUNTING WINDOW CLOSED. {sm['total'] - sm['todo']} of {sm['total']} nuclei done "
          f"({sm['counted']} counted, {sm['skipped']} skipped, {sm['bad']} bad outline, {sm['todo']} to do).")
    if sm["todo"]:
        print(f"Not finished yet: run `focicounter annotate {a.analysis}` again to continue.")
    elif sm["counted"] < 10:
        print("Fewer than 10 usable hand counts: consider counting more (the 'Count 5 more' button).")
    else:
        print(f"Ready for the next step: focicounter calibrate {a.analysis}")


def _review(a: argparse.Namespace) -> None:
    import napari

    from .review import ReviewSession, ReviewWindow

    session = ReviewSession(a.analysis)
    print(f"The review window is open: {session.n} images; {session.n_suspect_fields()} have nuclei marked "
          "yellow to check. Everything is saved automatically.")
    ReviewWindow(session)
    napari.run()
    from . import exclusions

    n = len(exclusions.excluded_ids(session.a))
    print(f"REVIEW WINDOW CLOSED. {n} nuclei excluded in total.")


def _list(a: argparse.Namespace) -> None:
    from .analysis import METADATA_FILE, Analysis

    root = Path(a.root)
    found = sorted(p.parent for p in root.glob(f"*/{METADATA_FILE}")) if root.is_dir() else []
    if not found:
        print(f"No analyses found in {root.resolve()}")
        return
    for d in found:
        try:
            an = Analysis(d)
            print(f"{an.meta.name}  (created {an.meta.created[:10]}, {len(an.meta.fields)} images)  "
                  f"folder: {d.resolve()}\n    NEXT STEP: {next_step(an)}")
        except Exception as e:  # noqa: BLE001 - one broken folder must not hide the others
            print(f"{d.name}: could not be read ({type(e).__name__}: {e})")


def _demo(a: argparse.Namespace) -> None:
    from .demo import GROUPS, make_demo

    out = make_demo(a.out_dir, seed=a.seed)
    print(f"Demo images written to {out.resolve()}: groups {list(GROUPS)}, 3 images each, channels DAPI "
          "(nuclei) and 53BP1 (foci). True counts: truth.csv and truth_summary.csv.\n"
          f"Next: focicounter init \"{out}\" --name demo --nuclear DAPI --foci 53BP1")


def _demo_fill(a: argparse.Namespace) -> None:
    from .analysis import Analysis
    from .demo import fill_true_counts

    n = fill_true_counts(Analysis(a.analysis))
    print(f"DEMO: filled {n} hand counts with the true counts (instead of clicking).\n"
          f"Next: focicounter calibrate {a.analysis}")


def _demo_check(a: argparse.Namespace) -> None:
    from .analysis import Analysis
    from .demo import check

    res = check(Analysis(a.analysis))
    print(f"DEMO CHECK against the true counts ({res['n']} nuclei): R2 (y = x) {res['r2_identity']:.2f}, "
          f"MAE {res['mae']:.1f} foci per nucleus, bias {res['bias']:+.1f}")
    for g, v in res["groups"].items():
        print(f"  {g}: true mean {v['true_mean']}, FociCounter mean {v['counted_mean']} ({v['n']} nuclei)")


def _doctor(a: argparse.Namespace) -> None:
    from .doctor import run

    if run(models=a.models, workdir=a.workdir):
        raise SystemExit(1)


def _inspect(a: argparse.Namespace) -> None:
    from .io import inspect_image

    print(json.dumps(inspect_image(a.image, scene=a.scene), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="focicounter", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    from . import __version__

    p.add_argument("--version", action="version", version=f"focicounter {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="create an analysis folder from an image folder (sub-folders = groups)")
    s.add_argument("input_dir")
    s.add_argument("--name", required=True)
    s.add_argument("--root", default="analyses")
    s.add_argument("--config", default=None, help="YAML settings file (default: built-in defaults)")
    s.add_argument("--nuclear", default=None, help="nuclear channel name or index (default DAPI)")
    s.add_argument("--foci", nargs="+", default=None, help="foci channel name(s) or index(es)")
    s.add_argument("--instructions", default=None, help="the user's instructions, stored verbatim")
    s.add_argument("--instructions-file", default=None)
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    s.add_argument("--no-hash", action="store_true", help="skip SHA-256 of inputs (faster, less safe)")
    s.set_defaults(func=_init)

    for name, helptext in (("segment", "segment nuclei + morphology (stage 3)"),
                           ("sample", "draw the calibration sample (stage 4)"),
                           ("calibrate", "tune detector settings to the hand counts (stage 5)"),
                           ("count", "count foci in all nuclei and export Excel (stage 6)")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("analysis")
        if name == "sample":
            s.add_argument("--force", action="store_true", help="discard existing hand counts")
            s.add_argument("--add", type=int, default=0, metavar="N",
                           help="add N nuclei to the existing sample, keeping the hand counts")
        if name == "count":
            s.add_argument("--uncalibrated", action="store_true", help="dry run with current settings")
        s.set_defaults(func=_stage(name))

    s = sub.add_parser("annotate", help="hand-count the calibration sample in napari")
    s.add_argument("analysis")
    s.add_argument("--annotator", default=None)
    s.set_defaults(func=_annotate)

    s = sub.add_parser("review", help="check nucleus outlines and exclude bad ones (napari)")
    s.add_argument("analysis")
    s.set_defaults(func=_review)

    s = sub.add_parser("status", help="show the stages of an analysis")
    s.add_argument("analysis")
    s.set_defaults(func=_status)

    s = sub.add_parser("list", help="list the analyses in a results folder and their next step")
    s.add_argument("root", nargs="?", default="analyses")
    s.set_defaults(func=_list)

    s = sub.add_parser("demo", help="write a small synthetic experiment with known foci counts")
    s.add_argument("out_dir")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_demo)

    s = sub.add_parser("demo-fill", help="demo only: fill the hand counts with the true counts (skip clicking)")
    s.add_argument("analysis")
    s.set_defaults(func=_demo_fill)

    s = sub.add_parser("demo-check", help="demo only: compare the final counts with the true counts")
    s.add_argument("analysis")
    s.set_defaults(func=_demo_check)

    s = sub.add_parser("doctor", help="check that this computer can run FociCounter")
    s.add_argument("--models", action="store_true", help="also download the Cellpose and Spotiflow weights")
    s.add_argument("--workdir", default=".", help="folder whose free disk space is checked")
    s.set_defaults(func=_doctor)

    s = sub.add_parser("inspect", help="print an image's metadata and channel statistics")
    s.add_argument("image")
    s.add_argument("--scene", type=int, default=0)
    s.set_defaults(func=_inspect)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    try:
        args.func(args)
    except (FileNotFoundError, FileExistsError, ValueError, KeyError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
