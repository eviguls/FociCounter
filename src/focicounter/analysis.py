"""An analysis = one folder ``analyses/<name>/`` with ONE metadata file, ``analysis.yaml``.

The metadata file holds everything needed to reproduce or audit the analysis:

* the user's instructions, verbatim, and when the analysis was created;
* the frozen input data set: every field (image file + scene), its group (= sub-folder name),
  size / modification time / SHA-256, channel names and pixel size;
* the validated ``Settings``;
* software versions;
* the state of each stage (segment, sample, calibrate, count) incl. calibration results.

Everything else in the folder is a *derived* artefact (masks, tables, Excel, QC images) that the
stages can regenerate from ``analysis.yaml`` + the input files. Layout::

    analyses/<name>/
      analysis.yaml                 the one metadata file
      masks/nuclei/<field>.tif      nucleus label masks (IDs = nucleus_id)
      masks/foci/<field>__<ch>.tif  foci label masks
      tables/nuclei.csv             per-nucleus morphology
      tables/foci.csv               per-focus table;  tables/nuclei_foci.csv per-nucleus counts
      calibration/                  sample.csv, manual_counts.csv, points/, report.csv, plots
      qc/                           overlays for visual checks
      results.xlsx                  the export
"""

from __future__ import annotations

import hashlib
import importlib.metadata as im
import platform
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings

METADATA_FILE = "analysis.yaml"
UNGROUPED = "ungrouped"
IMAGE_SUFFIXES = (".czi", ".tif", ".tiff", ".ome.tif", ".ome.tiff", ".nd2", ".lif", ".png", ".jpg")
_VERSIONED = ("focicounter", "numpy", "scipy", "scikit-image", "pandas", "bioio", "bioio-czi",
              "cellpose", "spotiflow", "torch", "pydantic")


class FieldOfView(BaseModel):
    """One field of view = one (file, scene). The unit of sampling and of masks."""

    model_config = ConfigDict(extra="forbid")
    field_id: str            # stable, filesystem-safe id, e.g. "WT__img01" or "WT__img01__s1"
    path: str                # absolute path of the original file (never modified)
    relpath: str             # path relative to the input folder
    scene: int = 0
    group: str               # first-level sub-folder of the input folder (UNGROUPED if none)
    channel_names: list[str]
    pixel_size_um: float | None
    shape: dict[str, int]
    size_bytes: int
    mtime: float
    sha256: str | None = None


class StageRecord(BaseModel):
    model_config = ConfigDict(extra="allow")
    finished: str | None = None


class AnalysisMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = 1
    name: str
    created: str
    instructions: str = ""   # the user's words, verbatim
    input_dir: str
    fields: list[FieldOfView]
    settings: Settings = Field(default_factory=Settings)
    software: dict[str, str] = Field(default_factory=dict)
    stages: dict[str, StageRecord] = Field(default_factory=dict)

    @property
    def groups(self) -> list[str]:
        return sorted({f.group for f in self.fields})


class Analysis:
    """Handle on an analysis folder: paths + load/save of the metadata file."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.meta = AnalysisMeta.model_validate(yaml.safe_load(self.meta_path.read_text(encoding="utf-8")))

    # ---- paths ------------------------------------------------------------------------------
    @property
    def meta_path(self) -> Path:
        return self.root / METADATA_FILE

    def path(self, *parts: str) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def nuclei_mask(self, field_id: str) -> Path:
        return self.path("masks", "nuclei", f"{field_id}.tif")

    def foci_mask(self, field_id: str, channel: str) -> Path:
        return self.path("masks", "foci", f"{field_id}__{safe_id(channel)}.tif")

    @property
    def settings(self) -> Settings:
        return self.meta.settings

    def field(self, field_id: str) -> FieldOfView:
        for f in self.meta.fields:
            if f.field_id == field_id:
                return f
        raise KeyError(field_id)

    # ---- persistence ------------------------------------------------------------------------
    def save(self) -> None:
        data = self.meta.model_dump(mode="json")
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
        tmp.replace(self.meta_path)  # atomic: a crash never leaves a half-written metadata file

    def record_stage(self, stage: str, **info: Any) -> None:
        self.meta.stages[stage] = StageRecord(finished=_now(), **info)
        self.save()

    def stage(self, stage: str) -> StageRecord | None:
        return self.meta.stages.get(stage)

    def require(self, stage: str) -> StageRecord:
        rec = self.stage(stage)
        if rec is None:
            raise RuntimeError(f"stage '{stage}' has not been run for analysis {self.meta.name!r}")
        return rec

    def invalidate(self, *stages: str) -> None:
        """Forget downstream stages when an upstream one is re-run."""
        for s in stages:
            self.meta.stages.pop(s, None)
        self.save()

    def verify_inputs(self, deep: bool = False) -> None:
        """Fail if an input file changed since the analysis was created (the data set is frozen)."""
        for f in self.meta.fields:
            p = Path(f.path)
            if not p.exists():
                raise FileNotFoundError(f"input moved or deleted: {p}")
            st = p.stat()
            if st.st_size != f.size_bytes or (deep and f.sha256 and sha256(p) != f.sha256):
                raise RuntimeError(f"input changed since the analysis was created: {p}")


# ---- creation -----------------------------------------------------------------------------------

def create_analysis(input_dir: str | Path, name: str, settings: Settings, instructions: str = "",
                    root: str | Path = "analyses", hash_inputs: bool = True) -> Analysis:
    """Discover images under ``input_dir`` and create ``<root>/<name>/analysis.yaml``.

    Groups are the first-level sub-folder names (files directly in ``input_dir`` are 'ungrouped').
    Only file headers are read, so this is fast even for large data sets.
    """
    from .io import list_scenes, read_header

    input_dir = Path(input_dir).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    out = Path(root) / safe_id(name)
    if (out / METADATA_FILE).exists():
        raise FileExistsError(f"analysis already exists: {out} (choose another --name)")
    files = discover_images(input_dir)
    if not files:
        raise FileNotFoundError(f"no images with suffix {IMAGE_SUFFIXES} under {input_dir}")

    fields: list[FieldOfView] = []
    for p in files:
        rel = p.relative_to(input_dir)
        group = rel.parts[0] if len(rel.parts) > 1 else UNGROUPED
        scenes = list_scenes(p)
        digest = sha256(p) if hash_inputs else None
        st = p.stat()
        for si in range(len(scenes)):
            hdr = read_header(p, scene=si)
            base = safe_id("__".join(rel.with_suffix("").parts))
            fid = base if len(scenes) == 1 else f"{base}__s{si}"
            fields.append(FieldOfView(
                field_id=fid, path=str(p), relpath=rel.as_posix(), scene=si, group=group,
                channel_names=hdr["channel_names"], pixel_size_um=hdr["physical_pixel_sizes_um"]["X"],
                shape=hdr["shape"], size_bytes=st.st_size, mtime=st.st_mtime, sha256=digest,
            ))
    _check_fields(fields, settings)

    out.mkdir(parents=True, exist_ok=False)
    meta = AnalysisMeta(name=safe_id(name), created=_now(), instructions=instructions,
                        input_dir=str(input_dir), fields=fields, settings=settings, software=software_versions())
    (out / METADATA_FILE).write_text(yaml.safe_dump(meta.model_dump(mode="json"), sort_keys=False,
                                                     allow_unicode=True, width=100), encoding="utf-8")
    return Analysis(out)


def _check_fields(fields: list[FieldOfView], settings: Settings) -> None:
    """Fail early (before any compute) on missing channels or pixel size."""
    from .config import resolve_channel

    ids = [f.field_id for f in fields]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"field ids collide after sanitising file names: {sorted(dupes)}")
    for f in fields:
        for key in [settings.channels.nuclear, *settings.channels.foci]:
            idx = resolve_channel(key, f.channel_names)
            if f.channel_names and idx >= len(f.channel_names):
                raise KeyError(f"{f.relpath}: channel {key!r} out of range {f.channel_names}")
        if settings.pixel_size_um is None and not f.pixel_size_um:
            raise ValueError(f"{f.relpath}: no pixel size in the file; set settings pixel_size_um")


def discover_images(input_dir: Path) -> list[Path]:
    """Image files under ``input_dir`` (recursive, sorted, hidden files skipped)."""
    out = []
    for p in sorted(input_dir.rglob("*")):
        rel = p.relative_to(input_dir)
        if p.is_file() and not any(part.startswith(".") for part in rel.parts) \
                and p.name.lower().endswith(IMAGE_SUFFIXES):
            out.append(p)
    return out


# ---- small utilities ----------------------------------------------------------------------------

def safe_id(text: str) -> str:
    """Filesystem- and Excel-safe identifier: keep letters, digits, '-', '_', '.'."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    if not s:
        raise ValueError(f"cannot make an id from {text!r}")
    return s


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def software_versions() -> dict[str, str]:
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in _VERSIONED:
        try:
            v[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            pass
    return v


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")
