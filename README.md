# FociCounter

Count DNA-damage-repair foci (γH2AX, 53BP1, RAD51 …) per nucleus in immunofluorescence images,
calibrated against your own hand counts, with a Claude agent doing the logistics.

```
images (CZI / OME-TIFF / TIFF / …, sub-folders = groups)
  │ focicounter init       analyses/<name>/analysis.yaml  (inputs frozen, instructions, settings)
  │ focicounter segment    nucleus masks + IDs + morphology            (Cellpose on DAPI)
  │ focicounter review     optional: click away nuclei with a wrong outline (unusual ones in yellow)
  │ focicounter sample     >= 10 random nuclei, >= 5 fields, >= 1 per group (blind)
  │ focicounter annotate   you click the foci of the sampled nuclei     (counting window)
  │ focicounter calibrate  settings tuned to agree with your counts, cross-validated, frozen
  │ focicounter count      every nucleus counted → results.xlsx + all masks
  ▼
results.xlsx: Simple · Group summary · Prism <channel> · Advanced (morphology) · Foci · Calibration
```

## Install for users (no coding needed)

You need the **Claude desktop app** and a paid Claude plan (Pro or higher).

1. In the Claude desktop app, open the **Code** tab, choose a folder to work in (for example
   `Documents`), and type:
   ```
   /plugin marketplace add eviguls/FociCounter
   /plugin install focicounter@focicounter-tools
   ```
2. Type `/focicounter:start` (or just say "count foci in my images").

### Commands in Claude

| Type | What it does |
|---|---|
| `/focicounter:start` | Start or continue an analysis of your own images (the full guided workflow) |
| `/focicounter:demo` | 10-minute practice run on built-in synthetic images with known answers |
| `/focicounter:status` | List your analyses and what each one needs next |
| `/focicounter:setup` | Install, check, repair or update the software on this computer |

You can also just describe what you want ("count the foci in my images") and Claude picks the
right one.

To get a newer version later, type `/plugin marketplace update focicounter-tools`; Claude then
updates the installation on the next start.

Claude greets you, installs everything FociCounter needs into a private folder (Python, packages
and the AI models, about 2 GB, 5-15 minutes, no administrator rights), and then walks you through
your analysis in plain language. Supported: Windows 10/11 (64-bit), macOS on Apple silicon, Linux
(x86-64).

## Install for developers

```bash
uv sync                      # Python 3.11 + exact versions from uv.lock into .venv
uv run focicounter doctor    # checks every dependency, incl. the napari window
uv run pytest -q
```

`uv.lock` is the single, cross-platform lock file. (`environment.yml` / `environment.lock.yml`
describe the older conda setup on the lab PC and will be removed once it runs on uv.)

## Run an analysis

Put the images of one experiment in a folder with **one sub-folder per group**:

```
D:/data/2026-12-veliparib/
  WT/        img01.czi  img02.czi ...
  PARPi/     img01.czi  ...
```

```bash
focicounter init D:/data/2026-12-veliparib --name veliparib_53bp1 --nuclear DAPI --foci GFP \
    --instructions "53BP1 foci 6 Gy 1 h; compare WT vs PARPi; ignore mitotic cells"
focicounter segment   analyses/veliparib_53bp1
focicounter review    analyses/veliparib_53bp1     # optional: exclude badly outlined nuclei
focicounter sample    analyses/veliparib_53bp1
focicounter annotate  analyses/veliparib_53bp1     # left-click foci, right-click removes
focicounter calibrate analyses/veliparib_53bp1     # prints agreement; see calibration/agreement.png
focicounter count     analyses/veliparib_53bp1     # → analyses/veliparib_53bp1/results.xlsx
focicounter status    analyses/veliparib_53bp1
```

**The counting window** shows one nucleus at a time (blue outline; neighbours in faint yellow), blind
to group and file. Left-click a focus to mark it, right-click to remove; buttons for *Next / Back*,
*No foci (0)*, *Skip* (can't count it: left out of the calibration) and *Bad outline* (left out of
the calibration and the results); skipped and bad nuclei are replaced by a new random nucleus of
the same group. *Count 5 more* adds nuclei. Every click is saved at once; when all nuclei are done
the window says so and offers to close. Reopening resumes at the first nucleus still to count.
To add nuclei from the command line: `focicounter sample ANALYSIS --add 12` (counts are kept).

**The review window** (`focicounter review`) shows every image with all nucleus outlines: blue =
fine, yellow = unusual size or shape (possible merge or fragment), red = excluded. Click a nucleus
to exclude it or bring it back. Excluded nuclei are never sampled, are ignored by `calibrate`, and
are left out of every result sheet (listed in the *Excluded* sheet and flagged in *Advanced*).

No napari? Open `calibration/sample_gallery.png` and type the counts into
`calibration/manual_counts.csv` (column `manual_count`; put any text in `exclude` to drop a
badly segmented nucleus).

### What is in an analysis folder

| Path | What |
|---|---|
| `analysis.yaml` | **The one metadata file**: your instructions (verbatim), every input file with group, channels, pixel size, size and SHA-256, the validated settings, software versions, and the record of each stage (incl. calibration scores and the frozen detector settings). |
| `masks/nuclei/<field>.tif` | Nucleus label masks; pixel value = nucleus number (opens in Fiji/QuPath/napari). |
| `masks/foci/<field>__<channel>.tif` | Foci label masks. |
| `tables/*.csv` | `nuclei.csv` (morphology), `nuclei_foci.csv` (per-nucleus counts), `foci.csv` (per focus). |
| `review/excluded_nuclei.csv` | Nuclei you excluded (bad outlines) and why. Re-running `segment` clears it. |
| `calibration/` | `sample.csv`, `manual_counts.csv`, `points/`, `report.csv` (every candidate's score), `cross_validation.csv`, `agreement.png` (scatter + Bland-Altman). |
| `qc/` | Overlays of every field for a quick visual check. |
| `results.xlsx` | The export. |

Nucleus IDs: `<field>#<n>`, e.g. `PARPi__img01#7`; `n` follows reading order (top-to-bottom,
left-to-right), matching the numbers on the QC overlays and the values in the mask.

### Settings

`configs/default.yaml` documents every setting. At `init` the settings are validated (typos are
errors) and copied into `analysis.yaml`; from then on that copy is the one that counts. Override
on the command line with `--set detector.classical.k=3.5` or `--config my.yaml`.

### Calibration in one paragraph

Each candidate setting in `calibration.search` (classical detector: `k`, `h`; Spotiflow:
probability threshold) counts the sampled nuclei. The objective is **R² about the line y = x**
(not Pearson r², which ignores a systematic 2× over-count). The winner is chosen on all hand
counts; an honest estimate of how well it generalises comes from **leave-one-field-out
cross-validation**. The winner is written into `analysis.yaml` together with a fingerprint of the
settings; `count` refuses to run if anything count-relevant changes afterwards. A cross-validated
score below `min_cv_score` (default 0.7) is flagged `reliable: false`.

## Working with the Claude agent

The agent runs the commands above, chooses channels and settings, reads the calibration report
and explains it. It **edits only settings and analysis folders, never the code in `src/`**, so
every result is reproducible from `analysis.yaml` + the input files.

## Methods text and citation

Template for a paper's methods (fill in the bracketed parts from `analysis.yaml`,
`calibration/` and `results.xlsx`):

> Foci were counted with FociCounter v[version] (https://github.com/eviguls/FociCounter). Nuclei
> were segmented on the [DAPI] channel with Cellpose-SAM [1]; nuclei touching the image border
> were excluded[, and nuclei with incorrect outlines were excluded after visual review (n = [N])].
> [53BP1] foci were detected with [Spotiflow [2] / a per-nucleus noise-normalised
> Laplacian-of-Gaussian detector]. Detector settings were calibrated against blind manual counts of
> [N] randomly sampled nuclei from [N] images covering all conditions, maximising agreement
> (R² about the identity line); leave-one-image-out cross-validation gave R² = [x], mean absolute
> error = [x] foci per nucleus and Bland-Altman bias = [x]. The calibrated settings were then
> applied unchanged to all [N] nuclei. Statistics used [per-image / per-experiment] means.

Please also cite the tools it builds on:

1. Pachitariu M., Rariden M., Stringer C. (2025). Cellpose-SAM: superhuman generalization for
   cellular segmentation. *bioRxiv*.
2. Dominguez Mantes A. et al. (2025). Spotiflow: accurate and efficient spot detection for
   fluorescence microscopy with deep stereographic flow regression. *Nature Methods*.
   https://doi.org/10.1038/s41592-025-02662-x

## Development

```
src/focicounter/
  config.py       validated settings (pydantic)          analysis.py  analysis folder + metadata
  io.py           bioio image reading                    imaging.py   field → projected 2D planes
  preprocess.py   z projection                           nuclei.py    Cellpose segmentation
  morphology.py   reading-order IDs, per-nucleus features
  detect_classical.py, detect_spotiflow.py   the two detectors;  foci.py  one front-end for both
  sampling.py     calibration sample                     calibration.py  grid search + CV (pure)
  metrics.py      agreement (R², CCC, Bland-Altman), point matching
  stages.py       the workflow stages (all file I/O)     export.py    Excel
  counting.py     hand-counting window (calibration)     review.py    segmentation review window
  exclusions.py   excluded nuclei (bad outlines)         cli.py       `focicounter` command
  annotator.py    single-image point annotator (detector benchmarking, scripts/annotate.py)
  doctor.py       installation check
.claude-plugin/   Claude plugin + marketplace manifests     skills/start/  the guided agent (/focicounter:start)
scripts/setup.*   one-command installers the agent runs (uv; Windows / macOS / Linux)
scripts/          research tools (point-level F1 benchmarking of detectors, image inspection)
```

```bash
uv run pytest -q             # synthetic end-to-end test runs without Cellpose/Spotiflow
ruff check src tests
```

### Detector benchmarking (research)

`scripts/annotate.py` + `scripts/evaluate.py` give point-level precision/recall/F1 of a detector
against blind point annotations (`data/annotations/`). Results so far (New-10, 5 nuclei, 191 foci):
classical k=3 F1 0.89, pretrained Spotiflow at 0.35× scale F1 0.92. Calibration lets each new
data set choose between them on your own counts.
