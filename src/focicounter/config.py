"""Validated analysis settings.

``Settings`` is the single, typed description of *how* an analysis runs. It is stored inside the
analysis metadata file (``analysis.yaml``) so every result can be traced to the exact settings that
produced it. Unknown keys are rejected (``extra="forbid"``): a typo in a YAML file fails loudly
instead of silently falling back to a default.

All physical sizes are in microns (µm, µm²) and converted with the image pixel size at run time.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ChannelKey = int | str  # channel index or (case-insensitive) channel name

# Settings sections whose change makes a stage's outputs stale (see Settings.fingerprint).
SEGMENTATION_KEYS = frozenset({"pixel_size_um", "channels", "projection", "segmentation"})
COUNT_KEYS = SEGMENTATION_KEYS | {"detector"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Channels(_Strict):
    nuclear: ChannelKey = "DAPI"
    foci: list[ChannelKey] = Field(default_factory=lambda: ["GFP"], min_length=1)


class Projection(_Strict):
    mode: Literal["mip", "best_focus"] = "mip"
    ref_channel: ChannelKey | None = None  # slice chooser for best_focus; None = nuclear channel


class Segmentation(_Strict):
    target_pixel_um: float = Field(0.2, gt=0)  # nuclear channel is downsampled to this for Cellpose
    diameter_um: float | None = Field(None, gt=0)  # None = Cellpose default
    min_area_um2: float = Field(20, ge=0)
    max_area_um2: float = Field(1000, gt=0)
    drop_edge: bool = True
    edge_margin_um: float = Field(1.0, ge=0)  # within this of the border = cut by the edge
    gpu: bool = False


class Classical(_Strict):
    """Per-nucleus noise-normalised LoG detector (see detect_classical.py)."""

    pad_um: float = 2.0
    clip_sigma: float = 3.0
    clip_iters: int = 5
    crowded_skew: float = 0.3
    min_radius_um: float = 0.15
    max_radius_um: float = 0.8
    n_scales: int = 6
    k: float = 3.0  # min peak height, noise units (k=3 beat k=4 on New-10: F1 0.89 vs 0.86)
    h: float = 2.0  # min h-dome prominence, noise units
    c: float = 2.0  # focus-mask threshold, noise units
    pan_nuclear_fraction: float = 0.5
    noise_estimator: Literal["mad", "highpass"] = "mad"
    highpass_sigma_px: float = 2.0
    mask_mode: Literal["abs", "relative"] = "relative"  # relative = halo-proof focus outlines
    mask_rel_fraction: float = 0.5


class SpotiflowCfg(_Strict):
    model: str = "general"
    target_pixel_um: float = Field(0.156, gt=0)  # 0.0548 µm/px -> input scale 0.35 (best on New-10)
    prob_threshold: float | None = Field(None, gt=0, lt=1)  # None = model default
    # "image": contrast set over the whole image (one Spotiflow run per image); "nucleus": each
    # nucleus is run on its own with its own contrast, so faint foci in a dim nucleus next to a
    # bright one are not lost (on the 53BP1 pilot: cross-validated R2 0.17 -> 0.47 with min_snr 2).
    normalize: Literal["image", "nucleus"] = "image"
    # Drop spots whose peak is less than this many noise SDs above the nucleus median (None = keep all).
    min_snr: float | None = Field(None, ge=0)


class Detector(_Strict):
    method: Literal["classical", "spotiflow"] = "classical"
    classical: Classical = Field(default_factory=Classical)
    spotiflow: SpotiflowCfg = Field(default_factory=SpotiflowCfg)


class Sampling(_Strict):
    """Calibration sample: random, reproducible, spread over fields and groups."""

    n_nuclei: int = Field(12, ge=3)  # >= 10 recommended; 12 leaves room for 1-2 unusable nuclei
    min_fields: int = Field(5, ge=1)
    min_per_group: int = Field(1, ge=0)
    seed: int = 0

    @model_validator(mode="after")
    def _consistent(self) -> Sampling:
        if self.min_fields > self.n_nuclei:
            raise ValueError("sampling.min_fields cannot exceed sampling.n_nuclei")
        return self


class Calibration(_Strict):
    """Grid search of detector settings against the user's hand counts.

    ``search`` maps a detector method to a grid of its parameters; candidates are the union of
    the per-method grids (method-specific, so grids are not multiplied across methods).
    """

    objective: Literal["r2_identity", "ccc"] = "r2_identity"
    search: dict[Literal["classical", "spotiflow"], dict[str, list[Any]]] = Field(
        default_factory=lambda: {
            "classical": {"k": [2.5, 3.0, 3.5, 4.0, 5.0], "h": [1.0, 2.0, 3.0]},
            "spotiflow": {"prob_threshold": [0.3, 0.4, 0.5, 0.6, 0.7], "normalize": ["image", "nucleus"],
                          "min_snr": [None, 2.0]},
        }
    )
    # Candidates scoring within ``tolerance`` of the best are considered tied; the tie goes to the
    # method listed first in ``search`` (classical = cheaper, more interpretable), then lower MAE.
    tolerance: float = Field(0.02, ge=0)
    min_cv_score: float = 0.7  # below this the calibration is flagged as unreliable

    @model_validator(mode="after")
    def _known_params(self) -> Calibration:
        allowed = {"classical": set(Classical.model_fields), "spotiflow": set(SpotiflowCfg.model_fields)}
        for method, grid in self.search.items():
            bad = set(grid) - allowed[method]
            if bad:
                raise ValueError(f"calibration.search.{method}: unknown parameter(s) {sorted(bad)}")
            for name, values in grid.items():
                if not values:
                    raise ValueError(f"calibration.search.{method}.{name}: empty list")
        return self


class Settings(_Strict):
    pixel_size_um: float | None = Field(None, gt=0)  # None = read from image metadata
    channels: Channels = Field(default_factory=Channels)
    projection: Projection = Field(default_factory=Projection)
    segmentation: Segmentation = Field(default_factory=Segmentation)
    detector: Detector = Field(default_factory=Detector)
    sampling: Sampling = Field(default_factory=Sampling)
    calibration: Calibration = Field(default_factory=Calibration)

    def fingerprint(self, keys: frozenset[str] | set[str]) -> str:
        """Short hash of the given top-level sections (detects edits after a stage has run)."""
        relevant = self.model_dump(mode="json", include=set(keys))
        sf = relevant.get("detector", {}).get("spotiflow", {})
        # options added in 0.5.0: left out while at their defaults, so analyses calibrated
        # before keep their fingerprint
        for k, default in (("normalize", "image"), ("min_snr", None)):
            if k in sf and sf[k] == default:
                del sf[k]
        return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:12]


# ---- helpers ---------------------------------------------------------------------------------

def load_settings(path: str | Path | None = None, overrides: list[str] | None = None) -> Settings:
    """Settings from a YAML file (or defaults) plus ``dotted.key=value`` overrides, validated."""
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return Settings.model_validate(apply_overrides(raw, overrides or []))


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides (values parsed as YAML) to a nested dict, in place."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        node = cfg
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def resolve_channel(key: ChannelKey, channel_names: list[str]) -> int:
    """Channel index from an index or a case-insensitive channel name."""
    if isinstance(key, int):
        return key
    names = [n.lower() for n in channel_names]
    if key.lower() in names:
        return names.index(key.lower())
    if key.isdigit():
        return int(key)
    raise KeyError(f"channel {key!r} not in {channel_names}")


def load_config(path: str | Path) -> dict[str, Any]:
    """Plain YAML dict (used by the legacy single-image annotator for old run folders)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
