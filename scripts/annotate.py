"""Annotate foci (ground truth) in napari, one nucleus at a time.

Usage: python scripts/annotate.py IMAGE --run outputs/<run_id> [--nuclei 5,11,7,17,13]
                                  [--channel GFP] [--annotator NAME] [--out data/annotations]
                                  [--no-proposals] [--name FOLDER_NAME]

--no-proposals starts every nucleus with an empty Points layer (unbiased ground truth); it saves
to data/annotations/<image_stem>_blind/ unless --name is given. Use --name when image stems
collide (e.g. 53bp1_6gy_old_New-04).

Without --nuclei, 5 nuclei are picked spanning low/median/high foci counts plus the most
clustered one. Saves data/annotations/<image_stem>/nucleus_<id>.csv and annotation_session.json.
"""

from __future__ import annotations

import argparse

from focicounter.annotator import HOWTO, Annotator


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--run", required=True, help="pipeline run directory with foci.csv / nuclei_labels.npy")
    ap.add_argument("--nuclei", default=None, help="comma-separated nucleus ids")
    ap.add_argument("--channel", default=None, help="foci channel (default: first foci channel of the run)")
    ap.add_argument("--annotator", default=None)
    ap.add_argument("--out", default="data/annotations")
    ap.add_argument("--no-proposals", action="store_true", help="start empty (blind annotation)")
    ap.add_argument("--name", default=None, help="annotation folder name (default: image stem[_blind])")
    a = ap.parse_args()
    nuclei = [int(s) for s in a.nuclei.split(",")] if a.nuclei else None

    import napari

    ann = Annotator(a.image, a.run, nuclei=nuclei, channel=a.channel, annotator=a.annotator, out_root=a.out,
                    proposals=not a.no_proposals, name=a.name)
    print(HOWTO.format(out=ann.out))
    print(f"nuclei: {ann.ids}")
    napari.run()
    ann.save()  # save the nucleus on screen when the window closes


if __name__ == "__main__":
    main()
