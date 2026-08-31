# Guided DCF-like BMS summary

Runtime profile: `full`; analyzed outer folds: [1, 2, 3, 4, 5].

BMS proposed affine supports over fixed, dimensionless coordinates. Formula-family selection used inner article folds; coefficients were re-fitted on complete outer-training articles with article-balanced physical constraints.

## Outer-OOF metrics

| model | records | articles | rmse | mae | median_ae | r2 | paper_macro_rmse | paper_macro_mae | paper_macro_median_ae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bms_extended | 906 | 68 | 2.17533 | 1.25943 | 0.792137 | 0.775041 | 1.51367 | 1.28308 | 1.12382 |
| bms_strict | 906 | 68 | 1.88418 | 1.12624 | 0.704153 | 0.831229 | 1.38417 | 1.16594 | 1.01225 |
| condition_only_anchor | 906 | 68 | 2.41112 | 1.44792 | 0.973364 | 0.723629 | 1.68395 | 1.43173 | 1.30386 |
| dcf_anchor | 906 | 68 | 1.88418 | 1.12624 | 0.704153 | 0.831229 | 1.38417 | 1.16594 | 1.01225 |

## Paired article comparisons

| comparison | candidate | comparator | article_macro_rmse_delta_mmol_g | article_cluster_95ci_low_mmol_g | article_cluster_95ci_high_mmol_g |
| --- | --- | --- | --- | --- | --- |
| bms_extended_minus_condition_only_anchor | bms_extended | condition_only_anchor | -0.170274 | -0.296167 | -0.0595029 |
| bms_extended_minus_dcf_anchor | bms_extended | dcf_anchor | 0.129502 | 0.0398296 | 0.246636 |
| bms_strict_minus_condition_only_anchor | bms_strict | condition_only_anchor | -0.299775 | -0.462862 | -0.157861 |
| bms_strict_minus_dcf_anchor | bms_strict | dcf_anchor | 0 | 0 | 0 |
| bms_extended_minus_bms_strict | bms_extended | bms_strict | 0.129502 | 0.0437433 | 0.250442 |

## Recovery decisions

```json
{
  "bms_extended": {
    "selected_exact_dcf_family_outer_folds": 3,
    "main_coordinate_inclusion_outer_folds": {
      "x_S": 4,
      "x_P": 5,
      "x_T": 5
    },
    "strong_recovery_rule": "exact affine DCF support selected in >=4/5 outer folds and each main coordinate included in >=4/5 outer folds",
    "strong_recovery_supported": false,
    "outer_fold_recurrence_is_not_independent_binomial_evidence": true
  },
  "bms_strict": {
    "selected_exact_dcf_family_outer_folds": 5,
    "main_coordinate_inclusion_outer_folds": {
      "x_S": 5,
      "x_P": 5,
      "x_T": 5
    },
    "strong_recovery_rule": "exact affine DCF support selected in >=4/5 outer folds and each main coordinate included in >=4/5 outer folds",
    "strong_recovery_supported": true,
    "outer_fold_recurrence_is_not_independent_binomial_evidence": true
  }
}
```

## Claim boundary

This is guided, physically constrained recovery of an empirical DCF-like scaling family. The coordinates, reference scales, basis library, and grammar were fixed before search. These results cannot establish a de novo universal adsorption law, a saturation capacity, or an equilibrium constant.
