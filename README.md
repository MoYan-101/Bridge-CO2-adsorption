# BRIDGE porous-carbon CO2 adsorption code and data

This repository provides the code and data for the BRIDGE porous-carbon CO2
adsorption study. It contains the manuscript analysis dataset, black-box models,
held-out SHAP analysis, and the descriptor-corrected Freundlich equation workflow.
Figures, manuscripts, tuning databases, and model checkpoints are not included.

## Contents

- `data/co2_adsorption.csv`: the single 1,293-record manuscript dataset;
- `regression_fitting/`: article-grouped black-box fitting and held-out SHAP;
- `symbolic_bms_search/`: equation fitting and guided BMS selection;
- `results/`: frozen numerical outputs and compact reference summaries;
- `scripts/`: verification and full-reproduction commands.

Dataset details are in `data/README.md`. Provenance notes are in `PROVENANCE.md`.

## Key results

- Final complete8 ANN: 295 records / 34 articles; article-averaged RMSE = 1.545 mmol g-1.
- Held-out SHAP ranking: pressure > BET surface area > temperature.
- DCF and strict BMS selected the same area-pressure-temperature equation in 5/5 folds.
- White-box article-held-out evaluation: R2 = 0.831; article-averaged RMSE = 1.384 mmol g-1.

## Installation

Python 3.11 is required.

```bash
conda env create -f environment.yml
conda activate bridge-co2
```

Or install into an existing Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
```

## Reproduction

Check the dataset, folds, checksums, and frozen headline results without training:

```bash
bash scripts/reproduce_fast.sh
```

Run the complete workflow:

```bash
BRIDGE_THREADS=4 bash scripts/reproduce_full.sh
```

Full outputs are written to `results/reproduced/`. The run is computationally
intensive. Strict BMS also requires the separately obtained, pinned
`machine-scientist` backend described in `THIRD_PARTY_NOTICES.md`.

## Citation and licenses

Before public release, update `CITATION.cff`, `LICENSE`, and `DATA_LICENSE.md` with
the final authors, DOI, repository URL, and approved reuse terms.
