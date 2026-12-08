# Agent rules for FociCounter

## Running analyses (the normal job)
- Use the `focicounter` CLI stages in order: `init` → `segment` → (optional: user excludes bad
  outlines with `review`) → `sample` → (user hand-counts with `annotate`) → `calibrate` → `count`.
  `focicounter status <analysis>` shows where an analysis is; its `NEXT STEP:` line says what to do.
- `review` and `annotate` open windows for the user: run them in the background and wait for the
  `... WINDOW CLOSED` line. Exclusions live in `review/excluded_nuclei.csv` (written by the windows).
- During analyses the agent edits **only** settings (`configs/*.yaml`, `--set`, or the `settings:`
  block of an `analysis.yaml`) and never `src/`. Code changes are a separate, explicit development
  task with tests.
- Record the user's instructions verbatim with `init --instructions` (or `--instructions-file`).
- Never edit `calibration/manual_counts.csv` values yourself: they are the user's ground truth.
- Never re-run `sample --force` on an analysis with hand counts without the user's OK (it discards them).
- After `calibrate`, report in-sample and cross-validated R² (y = x), MAE and Bland-Altman bias,
  and show `calibration/agreement.png`. If `reliable: false`, say so before running `count`.
- Raw data is **never committed** and never moved or modified; analyses live in `analyses/`
  (git-ignored).

## Environment (Windows lab PC)
- Use the `focicounter` conda env: `conda run -n focicounter focicounter ...` (or an activated
  shell). Do not call `envs/focicounter/python.exe` directly: without activation scipy/BLAS DLLs
  fail to load (Windows fatal exception 0xc06d007f).
- CPU only (no NVIDIA GPU).

## Development
- Run `python -m pytest -q` and `ruff check src tests` after any change to `src/`.
- Sibling folders `DOTS`, `focipipe`, `FOCI_QUPATH` are read-only references.
