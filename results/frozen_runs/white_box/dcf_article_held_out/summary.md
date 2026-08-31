# Descriptor-corrected Freundlich analysis

**Decision:** `TRANSFERABLE_EMPIRICAL_SCALING_SUPPORTED`

A compact dimensionless SBET term improves paper-held-out generalized-Freundlich predictions over a condition-only baseline across the observed porous-carbon literature corpus.

## Empirical equation and observed marginal ranges

`q = q_ref*(S_BET/(1000 m2 g-1))^alpha*(P/(1 bar))^n*exp[c_T*(1000 K)*(1/T-1/(298.15 K))]`

Full-core fit: q_ref=2.8139 mmol g-1, alpha=0.2432, n=0.5099, c_T=0.9127.

## Paper-grouped model comparison

| analysis_tier     | model                 |   rows |   papers |   rmse |    mae |   median_ae |     r2 |   paper_macro_rmse |   paper_macro_mae |   paper_macro_median_ae |   spearman |
|:------------------|:----------------------|-------:|---------:|-------:|-------:|------------:|-------:|-------------------:|------------------:|------------------------:|-----------:|
| homogeneous_core  | dcf_pressure_adaptive |    906 |       68 | 1.8871 | 1.1218 |      0.6954 | 0.8307 |             1.3547 |            1.1425 |                  0.9885 |     0.8296 |
| broad_sensitivity | langmuir_hill_sbet    |   1000 |       74 | 1.7348 | 1.1332 |      0.8036 | 0.8467 |             1.3552 |            1.1502 |                  1.0191 |     0.8140 |
| broad_sensitivity | dcf_sbet              |   1000 |       74 | 1.7765 | 1.1359 |      0.7941 | 0.8392 |             1.3608 |            1.1499 |                  1.0181 |     0.8149 |
| broad_sensitivity | dcf_pressure_adaptive |   1000 |       74 | 2.0064 | 1.1846 |      0.7771 | 0.7949 |             1.3613 |            1.1521 |                  1.0288 |     0.8199 |
| broad_sensitivity | dcf_joint             |   1000 |       74 | 1.7760 | 1.1393 |      0.8100 | 0.8393 |             1.3640 |            1.1545 |                  1.0247 |     0.8141 |
| homogeneous_core  | dcf_sbet              |    906 |       68 | 1.8842 | 1.1262 |      0.7042 | 0.8312 |             1.3842 |            1.1659 |                  1.0122 |     0.8267 |
| homogeneous_core  | langmuir_hill_sbet    |    906 |       68 | 1.8901 | 1.1286 |      0.7100 | 0.8302 |             1.3873 |            1.1686 |                  1.0142 |     0.8271 |
| homogeneous_core  | dcf_joint             |    906 |       68 | 1.9424 | 1.1413 |      0.7041 | 0.8206 |             1.3982 |            1.1768 |                  1.0119 |     0.8275 |
| homogeneous_core  | dcf_vmicro            |    906 |       68 | 2.1771 | 1.2006 |      0.7366 | 0.7747 |             1.4611 |            1.2308 |                  1.0642 |     0.8127 |
| homogeneous_core  | dcf_vtotal            |    906 |       68 | 1.9114 | 1.2325 |      0.8595 | 0.8263 |             1.4611 |            1.2504 |                  1.1016 |     0.7662 |
| broad_sensitivity | dcf_vtotal            |   1000 |       74 | 1.8529 | 1.2672 |      0.9658 | 0.8251 |             1.4847 |            1.2712 |                  1.1570 |     0.7426 |
| broad_sensitivity | dcf_vmicro            |   1000 |       74 | 2.1176 | 1.2701 |      0.8568 | 0.7716 |             1.4898 |            1.2571 |                  1.1131 |     0.7882 |
| broad_sensitivity | langmuir_sbet         |   1000 |       74 | 2.2033 | 1.2763 |      0.8242 | 0.7527 |             1.4919 |            1.2448 |                  1.0924 |     0.8077 |
| homogeneous_core  | nested_ml_baseline    |    906 |       68 | 2.4051 | 1.2098 |      0.7187 | 0.7250 |             1.5136 |            1.2772 |                  1.1039 |     0.8117 |
| homogeneous_core  | langmuir_sbet         |    906 |       68 | 2.9885 | 1.4288 |      0.8576 | 0.5754 |             1.6140 |            1.3319 |                  1.0896 |     0.8222 |
| homogeneous_core  | condition_only        |    906 |       68 | 2.4111 | 1.4479 |      0.9734 | 0.7236 |             1.6839 |            1.4317 |                  1.3039 |     0.6712 |
| broad_sensitivity | condition_only        |   1000 |       74 | 2.4132 | 1.5159 |      1.0722 | 0.7033 |             1.7372 |            1.4896 |                  1.3715 |     0.6621 |

| analysis_tier     | comparison                           |   paper_macro_rmse_delta |   ci_low |   ci_high | model_a_improves_if_negative   |
|:------------------|:-------------------------------------|-------------------------:|---------:|----------:|:-------------------------------|
| homogeneous_core  | dcf_sbet_minus_condition_only        |                  -0.2998 |  -0.4629 |   -0.1579 | True                           |
| homogeneous_core  | dcf_sbet_minus_dcf_vmicro            |                  -0.0769 |  -0.1957 |    0.0107 | False                          |
| homogeneous_core  | dcf_sbet_minus_dcf_vtotal            |                  -0.0769 |  -0.1256 |   -0.0229 | True                           |
| homogeneous_core  | dcf_sbet_minus_dcf_joint             |                  -0.0140 |  -0.0389 |    0.0008 | False                          |
| homogeneous_core  | dcf_pressure_adaptive_minus_dcf_sbet |                  -0.0295 |  -0.1240 |    0.0326 | False                          |
| homogeneous_core  | dcf_sbet_minus_langmuir_sbet         |                  -0.2299 |  -0.5388 |   -0.0020 | True                           |
| homogeneous_core  | dcf_sbet_minus_langmuir_hill_sbet    |                  -0.0032 |  -0.0123 |    0.0022 | False                          |
| homogeneous_core  | dcf_sbet_minus_nested_ml_baseline    |                  -0.1295 |  -0.3519 |    0.0625 | False                          |
| broad_sensitivity | dcf_sbet_minus_condition_only        |                  -0.3764 |  -0.5744 |   -0.2109 | True                           |
| broad_sensitivity | dcf_sbet_minus_dcf_vmicro            |                  -0.1290 |  -0.2383 |   -0.0340 | True                           |
| broad_sensitivity | dcf_sbet_minus_dcf_vtotal            |                  -0.1239 |  -0.1812 |   -0.0695 | True                           |
| broad_sensitivity | dcf_sbet_minus_dcf_joint             |                  -0.0032 |  -0.0121 |    0.0037 | False                          |
| broad_sensitivity | dcf_pressure_adaptive_minus_dcf_sbet |                   0.0005 |  -0.1430 |    0.1200 | False                          |
| broad_sensitivity | dcf_sbet_minus_langmuir_sbet         |                  -0.1311 |  -0.3682 |    0.0249 | False                          |
| broad_sensitivity | dcf_sbet_minus_langmuir_hill_sbet    |                   0.0056 |  -0.0195 |    0.0312 | False                          |

## Estimator-loss sensitivity

| loss    | model          |   rmse |    mae |   median_ae |     r2 |   paper_macro_rmse |   paper_macro_mae |   paper_macro_median_ae |   log_q_ref |   n_pressure |   c_temperature |   dcf_relative_paper_macro_improvement |   alpha_sbet |
|:--------|:---------------|-------:|-------:|------------:|-------:|-------------------:|------------------:|------------------------:|------------:|-------------:|----------------:|---------------------------------------:|-------------:|
| linear  | condition_only | 2.4111 | 1.4479 |      0.9734 | 0.7236 |             1.6839 |            1.4317 |                  1.3039 |      1.0072 |       0.5477 |          1.1062 |                                 0.1780 |     nan      |
| linear  | dcf_sbet       | 1.8842 | 1.1262 |      0.7042 | 0.8312 |             1.3842 |            1.1659 |                  1.0122 |      1.0346 |       0.5099 |          0.9127 |                                 0.1780 |       0.2432 |
| soft_l1 | condition_only | 2.3901 | 1.4149 |      0.9359 | 0.7284 |             1.6684 |            1.4121 |                  1.2655 |      1.0374 |       0.5437 |          1.1810 |                                 0.1796 |     nan      |
| soft_l1 | dcf_sbet       | 1.8956 | 1.1053 |      0.6834 | 0.8292 |             1.3688 |            1.1518 |                  1.0010 |      1.0598 |       0.5016 |          1.0073 |                                 0.1796 |       0.2438 |

## Langmuir/Hill saturation identifiability

| model              |   rows |   papers |   curves_with_at_least_3_pressures |   papers_with_at_least_1_resolved_curve |   parameter_count |   jacobian_rank |   jacobian_condition_number |   corr_log_capacity_log_equilibrium_constant | bound_hits   |   log_capacity_reference |   log_equilibrium_constant |   reference_saturation_fraction |   weighted_log_residual_rmse |
|:-------------------|-------:|---------:|-----------------------------------:|----------------------------------------:|------------------:|----------------:|----------------------------:|---------------------------------------------:|:-------------|-------------------------:|---------------------------:|--------------------------------:|-----------------------------:|
| langmuir_sbet      |    906 |       68 |                                 12 |                                       2 |                 4 |               4 |                     11.7738 |                                      -0.9777 | none         |                   2.5962 |                    -1.2717 |                          0.2190 |                       0.5139 |
| langmuir_hill_sbet |    906 |       68 |                                 12 |                                       2 |                 5 |               5 |                    389.7377 |                                      -1.0000 | none         |                   5.3683 |                    -4.3193 |                          0.0131 |                       0.4895 |

## Descriptor selection and cohort uncertainty

| analysis_tier     |   outer_fold | candidate   |   inner_paper_macro_rmse | selected   |
|:------------------|-------------:|:------------|-------------------------:|:-----------|
| homogeneous_core  |            1 | dcf_sbet    |                   1.5300 | True       |
| homogeneous_core  |            2 | dcf_sbet    |                   1.3757 | True       |
| homogeneous_core  |            3 | dcf_sbet    |                   1.4192 | True       |
| homogeneous_core  |            4 | dcf_sbet    |                   1.2055 | True       |
| homogeneous_core  |            5 | dcf_sbet    |                   1.3174 | True       |
| broad_sensitivity |            1 | dcf_sbet    |                   1.3624 | True       |
| broad_sensitivity |            2 | dcf_sbet    |                   1.2696 | True       |
| broad_sensitivity |            3 | dcf_sbet    |                   1.3623 | True       |
| broad_sensitivity |            4 | dcf_sbet    |                   1.3571 | True       |
| broad_sensitivity |            5 | dcf_sbet    |                   1.3361 | True       |

| analysis_tier     | parameter     |   median |   ci_low |   ci_high |   positive_fraction |   replicates |
|:------------------|:--------------|---------:|---------:|----------:|--------------------:|-------------:|
| homogeneous_core  | q_ref         |   2.8144 |   2.5585 |    3.1183 |              1.0000 |         1000 |
| homogeneous_core  | alpha_sbet    |   0.2425 |   0.1814 |    0.3338 |              1.0000 |         1000 |
| homogeneous_core  | n_pressure    |   0.5098 |   0.4570 |    0.5887 |              1.0000 |         1000 |
| homogeneous_core  | c_temperature |   0.9262 |   0.4602 |    1.3172 |              1.0000 |         1000 |
| broad_sensitivity | q_ref         |   2.7355 |   2.4779 |    3.0178 |              1.0000 |         1000 |
| broad_sensitivity | alpha_sbet    |   0.3283 |   0.2305 |    0.4484 |              1.0000 |         1000 |
| broad_sensitivity | n_pressure    |   0.5020 |   0.4490 |    0.5747 |              1.0000 |         1000 |
| broad_sensitivity | c_temperature |   0.9097 |   0.4456 |    1.3360 |              1.0000 |         1000 |

## Repeated paper-holdout sensitivity

DCF improved 96.7% of 30 repeated paper holdouts; median relative improvement was 17.3%.

## Expanding-year transfer

|   test_year |   train_rows |   train_papers |   test_rows |   test_papers | model    |   paper_macro_rmse |   rmse |    mae |   median_ae |      r2 |   dcf_relative_paper_macro_improvement |
|------------:|-------------:|---------------:|------------:|--------------:|:---------|-------------------:|-------:|-------:|------------:|--------:|---------------------------------------:|
|        2023 |          164 |             12 |          65 |             9 | dcf_sbet |             2.7099 | 4.1551 | 1.8813 |      1.0917 |  0.4771 |                                 0.1340 |
|        2024 |          229 |             21 |         393 |            19 | dcf_sbet |             1.2503 | 1.2557 | 0.9448 |      0.7594 |  0.8629 |                                 0.2684 |
|        2025 |          622 |             40 |         170 |            17 | dcf_sbet |             1.5854 | 3.0032 | 1.7373 |      0.6852 |  0.8544 |                                 0.2270 |
|        2026 |          792 |             57 |         114 |            11 | dcf_sbet |             1.0865 | 1.3451 | 0.9766 |      0.6529 | -0.2137 |                                 0.1036 |

## Leave-one-precursor-family-out transfer

| held_out_family               |   test_rows |   test_papers | model    |   paper_macro_rmse |   rmse |    mae |   median_ae |     r2 |   dcf_relative_paper_macro_improvement |
|:------------------------------|------------:|--------------:|:---------|-------------------:|-------:|-------:|------------:|-------:|---------------------------------------:|
| coal/pitch/tar/coke           |          66 |             6 | dcf_sbet |             1.9025 | 3.0573 | 1.9483 |      0.6864 | 0.1715 |                                 0.1206 |
| lignin/lignosulfonate         |         142 |             8 | dcf_sbet |             1.1377 | 1.0881 | 0.8586 |      0.7278 | 0.4827 |                                -0.1153 |
| nut/shell/seed                |         361 |            15 | dcf_sbet |             1.0371 | 1.1877 | 0.9287 |      0.7747 | 0.7610 |                                 0.1193 |
| other                         |          79 |             7 | dcf_sbet |             2.2217 | 2.6830 | 1.3966 |      0.4768 | 0.8870 |                                 0.2642 |
| polymer/resin                 |          16 |             2 | dcf_sbet |             0.5156 | 0.5856 | 0.5052 |      0.4753 | 0.3304 |                                 0.4522 |
| sludge/biowaste               |          89 |            10 | dcf_sbet |             1.3765 | 2.9470 | 1.7208 |      0.7960 | 0.8820 |                                 0.1941 |
| straw/husk/stalk/agro-residue |         105 |            12 | dcf_sbet |             1.3981 | 1.8057 | 1.2307 |      0.8679 | 0.8621 |                                 0.3044 |
| wood/sawdust/bamboo           |          48 |             8 | dcf_sbet |             1.1826 | 1.2712 | 0.9315 |      0.6734 | 0.0058 |                                 0.1423 |

## Independent matched-temperature transfer

At 1 bar, the paper-balanced q273/q298 factor is 1.462 [1.434, 1.508]. Leave-one-paper-out paper-macro RMSE is 0.531, versus 1.649 without the correction.
The global DCF coefficient independently implies a 273/298 factor of 1.326; the matched factor is therefore a separate fixed-condition result, not a direct validation of global c_T. A fixed 10% noninferiority sensitivity check against the nested black-box baseline did not pass.

## Regime behavior

| regime    | model          |   rows |   papers |   rmse |    mae |   median_ae |      r2 |   paper_macro_rmse |   paper_macro_mae |   paper_macro_median_ae |
|:----------|:---------------|-------:|---------:|-------:|-------:|------------:|--------:|-------------------:|------------------:|------------------------:|
| all       | condition_only |    906 |       68 | 2.4111 | 1.4479 |      0.9734 |  0.7236 |             1.6839 |            1.4317 |                  1.3039 |
| all       | dcf_sbet       |    906 |       68 | 1.8842 | 1.1262 |      0.7042 |  0.8312 |             1.3842 |            1.1659 |                  1.0122 |
| P<=1bar   | condition_only |    817 |       65 | 1.3068 | 1.0415 |      0.8751 |  0.3429 |             1.2196 |            1.0854 |                  1.0392 |
| P<=1bar   | dcf_sbet       |    817 |       65 | 1.1177 | 0.8453 |      0.6520 |  0.5193 |             1.0674 |            0.9302 |                  0.8380 |
| P>1bar    | condition_only |     89 |        7 | 6.5958 | 5.1790 |      4.0529 |  0.4394 |             6.7732 |            6.0374 |                  5.6882 |
| P>1bar    | dcf_sbet       |     89 |        7 | 4.9671 | 3.7053 |      2.9739 |  0.6821 |             4.9307 |            4.3204 |                  4.0482 |
| 273K      | condition_only |    374 |       45 | 2.2150 | 1.4793 |      1.1596 |  0.7662 |             1.6209 |            1.4178 |                  1.2577 |
| 273K      | dcf_sbet       |    374 |       45 | 1.8892 | 1.2192 |      0.8089 |  0.8299 |             1.3958 |            1.1966 |                  1.0677 |
| 298K      | condition_only |    423 |       50 | 2.6075 | 1.4417 |      0.8489 |  0.6367 |             1.6670 |            1.4932 |                  1.3809 |
| 298K      | dcf_sbet       |    423 |       50 | 1.8902 | 1.0726 |      0.6662 |  0.8091 |             1.2666 |            1.1344 |                  1.0631 |
| other_T   | condition_only |    109 |       14 | 2.2590 | 1.3644 |      0.9477 |  0.8084 |             1.4636 |            1.2370 |                  1.1083 |
| other_T   | dcf_sbet       |    109 |       14 | 1.8433 | 1.0154 |      0.5634 |  0.8724 |             1.2687 |            1.0481 |                  0.8998 |
| 273K_1bar | condition_only |    276 |       44 | 1.5970 | 1.3493 |      1.3323 | -0.1055 |             1.3939 |            1.2929 |                  1.2619 |
| 273K_1bar | dcf_sbet       |    276 |       44 | 1.4040 | 1.1376 |      1.0603 |  0.1455 |             1.2202 |            1.1138 |                  1.0848 |
| 298K_1bar | condition_only |    290 |       46 | 1.2199 | 1.0205 |      1.0064 | -0.2365 |             1.0899 |            1.0028 |                  0.9782 |
| 298K_1bar | dcf_sbet       |    290 |       46 | 0.9822 | 0.8103 |      0.7738 |  0.1983 |             0.8944 |            0.8153 |                  0.7890 |

## Within-paper material-order reversals

| condition   | descriptor      |   comparable_pairs |   contributing_papers |   reversal_pairs |   reversal_fraction |
|:------------|:----------------|-------------------:|----------------------:|-----------------:|--------------------:|
| 298K_1bar   | Sbet (m2g-1)    |               1561 |                    41 |              489 |              0.3133 |
| 298K_1bar   | Vtotal (cm3g-1) |               1554 |                    41 |              539 |              0.3468 |
| 298K_1bar   | Vmicro (cm3g-1) |               1546 |                    41 |              480 |              0.3105 |
| 273K_1bar   | Sbet (m2g-1)    |               1510 |                    38 |              400 |              0.2649 |
| 273K_1bar   | Vtotal (cm3g-1) |               1502 |                    38 |              437 |              0.2909 |
| 273K_1bar   | Vmicro (cm3g-1) |               1491 |                    38 |              372 |              0.2495 |

The supported claim is a transferable empirical scaling correction across the observed porous-carbon corpus. It is not an unconditional law, causal material-ranking rule, or identified saturation mechanism. The 1-bar temperature factor is an independent matched contrast and must not be extrapolated beyond 273-298 K or interpreted as Qst.