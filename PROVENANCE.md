# Provenance boundaries

## Single paper-analysis dataset

All reported black-box and white-box numbers are tied to
`data/co2_adsorption.csv`. The fixed article registry is stored with the frozen
results at `results/frozen_runs/black_box/folds/article_outer_folds.csv`.

The public CSV is byte-identical to the manuscript analysis snapshot. A later
audit found metadata corrections, two duplicate broad-only rows, and three Ref 28
carbon-value corrections. The Ref 28 rows lack micropore volume and enter none of
the reported modeling cohorts, so those findings do not change the main black-box
or white-box claims. They are documented in `data/README.md`; no second competing
dataset view is distributed.

No reported uptake, pressure, temperature, model input, or equation result was
silently changed during release assembly.

## Black-box execution provenance

The five primary complete8 runs and five ANN-SHAP runs preserve their execution
timestamps, package versions, source/input hashes, selected parameters, folds,
OOF predictions, and diagnostics. Workstation paths were rewritten to repository-
relative paths after copying. Each run manifest retains the execution-time runner
hash separately from the hash of the portable release runner.

The `lambda_OF=0.03` and `0.07` directories are the completed merged nine-model
runs. Their manifests retain the component run IDs but do not distribute the
interrupted source directories or Optuna trial databases.

## White-box DCF provenance

The active DCF tables came from the legacy publication-analysis snapshot recorded
from a dirty worktree. The numerical tables and OOF predictions are distributed
because they are the direct evidence behind the manuscript, but they are not
described as a newly frozen clean rerun. This limitation is explicit in
`results/frozen_runs/white_box/dcf_article_held_out/release_manifest.json`.

## Strict-BMS provenance

The strict-BMS run has matching execution-time hashes for its local runner,
adapter, and evaluation protocol. The release version adds portable paths and an
explicit `--bms-source` argument. The third-party backend is pinned to commit
`c790f7cf35b5327deaf6e1a7fc9d4f02f6fb7fd9` and is not redistributed.

## Scope exclusions

The repository intentionally excludes:

- figures and their build scripts;
- manuscripts, presentations, and publisher PDFs;
- raw XLSX workbooks containing document metadata;
- tuning databases and intermediate trial trees;
- checkpoints, caches, temporary outputs, and legacy random-row workflows.
