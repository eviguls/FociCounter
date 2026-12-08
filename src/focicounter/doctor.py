"""`focicounter doctor`: check that this computer can run the whole workflow.

Each check prints one line (OK / FAIL + how to fix). With ``models=True`` the Cellpose and
Spotiflow weights are downloaded once, so the first real analysis does not stall on a download.
"""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

PACKAGES = ("numpy", "scipy", "skimage", "pandas", "pydantic", "openpyxl", "tifffile", "bioio",
            "bioio_czi", "bioio_ome_tiff", "bioio_tifffile", "torch", "cellpose", "spotiflow", "napari")


def _check(name: str, fn: Callable[[], str]) -> bool:
    try:
        detail = fn()
        print(f"  OK    {name}: {detail}")
        return True
    except Exception as e:  # noqa: BLE001 - every failure is reported, none is fatal here
        print(f"  FAIL  {name}: {type(e).__name__}: {e}")
        return False


def _version(mod: str) -> Callable[[], str]:
    def f() -> str:
        m = importlib.import_module(mod)
        return str(getattr(m, "__version__", "installed"))
    return f


def _qt() -> str:
    from napari._qt.qt_main_window import _QtMainWindow  # noqa: F401  (fails on Qt/napari mismatch)
    from qtpy import API_NAME, QT_VERSION  # napari's Qt shim

    return f"{API_NAME} (Qt {QT_VERSION})"


def _disk(path: Path) -> str:
    free_gb = shutil.disk_usage(path).free / 1e9
    if free_gb < 5:
        raise RuntimeError(f"only {free_gb:.1f} GB free in {path}; keep >= 5 GB for analyses")
    return f"{free_gb:.0f} GB free"


def _cellpose_weights() -> str:
    from cellpose import models

    models.CellposeModel(gpu=False)
    return "cpsam weights ready"


def _spotiflow_weights() -> str:
    from spotiflow.model import Spotiflow

    Spotiflow.from_pretrained("general", map_location="cpu")
    return "'general' weights ready"


def run(models: bool = False, workdir: str | Path = ".") -> int:
    print(f"FociCounter doctor - Python {platform.python_version()} on {platform.platform()}")
    ok = sys.version_info[:2] in ((3, 11), (3, 12))
    print(f"  {'OK  ' if ok else 'FAIL'}  python: {platform.python_version()} (3.11 or 3.12 needed)")
    results = [ok, _check("disk space", lambda: _disk(Path(workdir).resolve()))]
    results += [_check(p, _version(p)) for p in PACKAGES]
    results.append(_check("hand-counting window (Qt)", _qt))
    if models:
        results.append(_check("Cellpose model", _cellpose_weights))
        results.append(_check("Spotiflow model", _spotiflow_weights))
    n_bad = results.count(False)
    print("ALL CHECKS PASSED" if not n_bad else f"{n_bad} CHECK(S) FAILED")
    return 0 if not n_bad else 1
