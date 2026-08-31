# Result artifacts

- `frozen_runs/black_box/complete8/` contains the five nine-model primary OOF runs.
- `frozen_runs/black_box/complete8_shap/` contains five final-ANN held-out SHAP runs.
- `frozen_runs/white_box/dcf_article_held_out/` contains DCF selection, fitting,
  OOF prediction, ablation, transfer, and physical-boundary tables.
- `frozen_runs/white_box/strict_bms_full_20260805/` contains the complete guided
  strict/extended BMS search tables.
- `reference/` contains compact claim-level summaries and evidence indexes.
- `reproduced/` is ignored by Git and reserved for local reruns.

No figure files are distributed. Paths that originally pointed to figures in the
workflow evidence indexes now point to their machine-readable source tables.
