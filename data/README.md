# Dataset

This directory contains one public dataset: `co2_adsorption.csv`.

It is the exact 1,293-row analysis snapshot used for the manuscript, covering
110 source references. Keeping the analysis-time values makes the distributed
predictions and reported metrics exactly traceable. SHA-256:

```text
c710ca584c217b459697c62ea54dc24872ddcf19d308e89a8c9c447ecbdce070
```

## Main columns

| Columns | Meaning |
|---|---|
| `record_id`, `paper_id`, `sample_id`, `curve_id` | Stable record, article, material, and curve identities |
| `Sbet (m2g-1)`, `Vtotal (cm3g-1)`, `Vmicro (cm3g-1)` | Reported pore descriptors |
| `P (bar)`, `T (K)` | Adsorption conditions |
| `C (%)`, `O (%)`, `N (%)` | Reported elemental composition; missing values were not imputed in `complete8` |
| `Uptake (mmolg-1)` | Harmonized CO2 uptake |
| `Carbon precursors`, `Sample name`, `DOI`, `Year`, `Title` | Source and material metadata |
| `analysis_tier` | Frozen cohort label used by the analysis code |
| QC and scope columns | Preserved curation decisions; not model predictors |

The code derives every modeling cohort from this file:

- `homogeneous_core`: 906 records / 68 articles;
- `complete8`: homogeneous-core rows with nonmissing C, O, and N — 295 records / 34 articles;
- broad sensitivity: complete structure, condition, and uptake fields — 1,000 records / 74 articles.

## Post-analysis audit note

A later audit identified bibliographic corrections, one inferred sample label,
two duplicate broad-only rows, and three Ref 28 carbon values (`record_id` 233:
76.43→66.26; 234: 71.52→76.43; 236: 66.52→71.52). The Ref 28 rows lack
micropore volume and do not enter `homogeneous_core`, `complete8`, or the broad
white-box sensitivity cohort. These findings do not change the paper's main
numerical claims. The CSV retains the manuscript-time values; the later findings
are disclosed here rather than distributed as additional competing dataset
versions.
