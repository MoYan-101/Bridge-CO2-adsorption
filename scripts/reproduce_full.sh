#!/usr/bin/env bash
set -euo pipefail

BRIDGE_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRIDGE_OUTPUT_ROOT="${BRIDGE_OUTPUT_ROOT:-$BRIDGE_REPO_ROOT/results/reproduced}"
BRIDGE_THREADS="${BRIDGE_THREADS:-4}"
cd "$BRIDGE_REPO_ROOT"

python scripts/check_python_version.py

for BRIDGE_LAMBDA in 0 0.005 0.01 0.03 0.07; do
  BRIDGE_LABEL="${BRIDGE_LAMBDA//./p}"
  python -m regression_fitting.paired_chemistry_comparison \
    --models all \
    --profiles complete8 \
    --tuning nested \
    --tune-trials 50 \
    --inner-folds 4 \
    --bootstrap-replicates 2000 \
    --seed 20260711 \
    --sample-weighting paper \
    --threads "$BRIDGE_THREADS" \
    --optuna-jobs 1 \
    --overfit-penalty-alpha "$BRIDGE_LAMBDA" \
    --output-dir "$BRIDGE_OUTPUT_ROOT/black_box/lambda_$BRIDGE_LABEL"

  python -m regression_fitting.paired_chemistry_shap \
    --run-dir "$BRIDGE_OUTPUT_ROOT/black_box/lambda_$BRIDGE_LABEL" \
    --models ANN \
    --profiles complete8 \
    --outer-folds all \
    --background-rows 50 \
    --threads "$BRIDGE_THREADS" \
    --output-dir "$BRIDGE_OUTPUT_ROOT/shap/lambda_$BRIDGE_LABEL"
done

python -m symbolic_bms_search.generalized_freundlich_analysis \
  --records data/co2_adsorption.csv \
  --output-dir "$BRIDGE_OUTPUT_ROOT/white_box/dcf" \
  --outer-splits 5 \
  --repeated-holdouts 30 \
  --bootstrap-replicates 2000 \
  --parameter-bootstrap-replicates 1000 \
  --seed 20260711

if [[ ! -d external/machine-scientist ]]; then
  echo "machine-scientist is not installed; see THIRD_PARTY_NOTICES.md" >&2
  exit 2
fi

python scripts/check_bms_backend.py external/machine-scientist

python -m symbolic_bms_search.run_dcf_like_bms \
  --runtime-profile full \
  --search-space both \
  --bms-source external/machine-scientist \
  --output-dir "$BRIDGE_OUTPUT_ROOT/white_box/strict_bms" \
  --seed 20260711 \
  --inner-folds 4 \
  --selection-tolerance 0.02
