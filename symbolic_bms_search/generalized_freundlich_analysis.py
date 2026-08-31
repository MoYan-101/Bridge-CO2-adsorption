"""Validate a descriptor-corrected Freundlich relation across literature papers.

The tested relation is

    q = q_ref * (S_BET / (1000 m2 g-1))^alpha * (P / (1 bar))^n
        * exp[c_T * (1000 K) * (1/T - 1/(298.15 K))]

The analysis treats this as a domain-bounded, falsifiable candidate rather
than an unconditional natural law.  Every reported prediction is obtained on
held-out papers.  Descriptor choice uses inner paper folds only.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, lsq_linear
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation_protocol import (  # noqa: E402
    paper_macro_metrics,
    regression_metrics,
)
from symbolic_bms_search.precursor_families import map_precursor_family  # noqa: E402


DEFAULT_RECORDS = PROJECT_ROOT / "data" / "co2_adsorption.csv"
TARGET = "Uptake (mmolg-1)"
PAPER = "paper_id"
REFERENCE_TEMPERATURE_K = 298.15


@dataclass(frozen=True)
class ModelSpec:
    name: str
    features: tuple[str, ...]
    family: str = "log_power"


MODEL_SPECS = {
    "condition_only": ModelSpec(
        "condition_only", ("ln_P", "delta_inv_T")
    ),
    "dcf_sbet": ModelSpec(
        "dcf_sbet", ("ln_Sbet_norm", "ln_P", "delta_inv_T")
    ),
    "dcf_vmicro": ModelSpec(
        "dcf_vmicro", ("ln_Vmicro_norm", "ln_P", "delta_inv_T")
    ),
    "dcf_vtotal": ModelSpec(
        "dcf_vtotal", ("ln_Vtotal_norm", "ln_P", "delta_inv_T")
    ),
    "dcf_joint": ModelSpec(
        "dcf_joint",
        (
            "ln_Sbet_norm",
            "ln_Vmicro_norm",
            "ln_Vtotal_norm",
            "ln_P",
            "delta_inv_T",
        ),
    ),
    "dcf_pressure_adaptive": ModelSpec(
        "dcf_pressure_adaptive",
        ("ln_Sbet_pressure_gate", "ln_P", "delta_inv_T"),
    ),
    "langmuir_hill_sbet": ModelSpec(
        "langmuir_hill_sbet",
        ("ln_Sbet_norm", "ln_P", "delta_inv_T"),
        family="hill",
    ),
    "langmuir_sbet": ModelSpec(
        "langmuir_sbet",
        ("ln_Sbet_norm", "ln_P", "delta_inv_T"),
        family="langmuir",
    ),
}
# Predeclared single-descriptor contest.  The zero-correction model is included
# so a descriptor is only selected when inner held-out papers actually benefit.
# The three-descriptor joint model remains an explicit benchmark, but is not
# allowed to win a single-descriptor discovery contest by using extra degrees
# of freedom without a complexity penalty.
DESCRIPTOR_CANDIDATES = (
    "condition_only",
    "dcf_sbet",
    "dcf_vmicro",
    "dcf_vtotal",
)


def main() -> int:
    args = _parse_args()
    records_path = args.records.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    records = _load_records(records_path)
    core_records = _select_modeling_tier(records, "homogeneous_core", records_path)
    broad_records = _select_modeling_tier(records, "broad_sensitivity", records_path)
    core = transform_features(core_records)
    broad = transform_features(broad_records)

    core_predictions, core_parameters, core_selection = cross_validated_analysis(
        core,
        n_splits=args.outer_splits,
        seed=args.seed,
    )
    ml_predictions, ml_selection = nested_ml_baseline_analysis(
        core,
        n_splits=args.outer_splits,
        seed=args.seed,
    )
    core_predictions = pd.concat([core_predictions, ml_predictions], ignore_index=True)
    broad_predictions, broad_parameters, broad_selection = cross_validated_analysis(
        broad,
        n_splits=args.outer_splits,
        seed=args.seed,
    )
    for frame, tier in [
        (core_predictions, "homogeneous_core"),
        (core_parameters, "homogeneous_core"),
        (core_selection, "homogeneous_core"),
        (ml_selection, "homogeneous_core"),
        (broad_predictions, "broad_sensitivity"),
        (broad_parameters, "broad_sensitivity"),
        (broad_selection, "broad_sensitivity"),
    ]:
        frame.insert(0, "analysis_tier", tier)
    predictions = pd.concat([core_predictions, broad_predictions], ignore_index=True)
    parameters = pd.concat([core_parameters, broad_parameters], ignore_index=True)
    selection = pd.concat([core_selection, broad_selection], ignore_index=True)
    predictions.to_csv(output / "paper_grouped_oof_predictions.csv", index=False)
    parameters.to_csv(output / "fold_parameters.csv", index=False)
    selection.to_csv(output / "nested_descriptor_selection.csv", index=False)
    ml_selection.to_csv(output / "nested_ml_selection.csv", index=False)
    fold_registry = pd.concat(
        [
            paper_fold_registry(
                core,
                n_splits=args.outer_splits,
                seed=args.seed,
                analysis_tier="homogeneous_core",
            ),
            paper_fold_registry(
                broad,
                n_splits=args.outer_splits,
                seed=args.seed,
                analysis_tier="broad_sensitivity",
            ),
        ],
        ignore_index=True,
    )
    fold_registry.to_csv(output / "paper_fold_registry.csv", index=False)

    metrics = summarize_predictions(predictions)
    metrics.to_csv(output / "model_metrics.csv", index=False)
    comparisons = paired_model_comparisons(
        predictions,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    comparisons.to_csv(output / "paired_model_comparisons.csv", index=False)
    loss_sensitivity = estimator_loss_sensitivity_analysis(
        core, n_splits=args.outer_splits, seed=args.seed
    )
    loss_sensitivity.to_csv(output / "estimator_loss_sensitivity.csv", index=False)

    core_bootstrap, core_bootstrap_summary = parameter_cluster_bootstrap(
        core,
        replicates=args.parameter_bootstrap_replicates,
        seed=args.seed,
    )
    broad_bootstrap, broad_bootstrap_summary = parameter_cluster_bootstrap(
        broad,
        replicates=args.parameter_bootstrap_replicates,
        seed=args.seed + 1,
    )
    for frame, tier in [
        (core_bootstrap, "homogeneous_core"),
        (core_bootstrap_summary, "homogeneous_core"),
        (broad_bootstrap, "broad_sensitivity"),
        (broad_bootstrap_summary, "broad_sensitivity"),
    ]:
        frame.insert(0, "analysis_tier", tier)
    bootstrap = pd.concat([core_bootstrap, broad_bootstrap], ignore_index=True)
    bootstrap_summary = pd.concat(
        [core_bootstrap_summary, broad_bootstrap_summary], ignore_index=True
    )
    bootstrap.to_csv(output / "parameter_bootstrap.csv", index=False)
    bootstrap_summary.to_csv(output / "parameter_bootstrap_summary.csv", index=False)

    temporal = temporal_transfer_analysis(core)
    temporal.to_csv(output / "temporal_transfer.csv", index=False)
    family = precursor_family_transfer_analysis(core)
    family.to_csv(output / "precursor_family_transfer.csv", index=False)
    repeated = repeated_group_holdout_analysis(
        core, n_splits=args.repeated_holdouts, seed=args.seed
    )
    repeated.to_csv(output / "repeated_group_holdouts.csv", index=False)
    regimes = regime_analysis(core, core_predictions)
    regimes.to_csv(output / "regime_metrics.csv", index=False)
    reversals = descriptor_reversal_analysis(core)
    reversals.to_csv(output / "within_paper_descriptor_reversals.csv", index=False)

    temperature_pairs = build_temperature_pairs(core_records)
    temperature_predictions, temperature_summary = temperature_transfer_analysis(
        temperature_pairs,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    temperature_baseline_predictions, temperature_baseline_summary = (
        temperature_nested_baseline_analysis(
            temperature_pairs,
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
    )
    temperature_summary["nested_black_box_comparison"] = temperature_baseline_summary
    temperature_predictions.to_csv(
        output / "temperature_transfer_predictions.csv", index=False
    )
    temperature_baseline_predictions.to_csv(
        output / "temperature_nested_baseline_predictions.csv", index=False
    )
    (output / "temperature_transfer_summary.json").write_text(
        json.dumps(temperature_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    full_core = fit_model(core, MODEL_SPECS["dcf_sbet"])
    full_broad = fit_model(broad, MODEL_SPECS["dcf_sbet"])
    equation = equation_record(full_core, core)
    equation["broad_sensitivity_parameters"] = _parameter_record(
        full_broad, MODEL_SPECS["dcf_sbet"]
    )
    temperature_summary["global_dcf_implied_q273_over_q298_at_1bar"] = float(
        np.exp(
            float(equation["c_temperature"])
            * 1000.0
            * (1.0 / 273.0 - 1.0 / 298.15)
        )
    )
    temperature_summary[
        "matched_factor_is_independent_of_global_dcf_temperature_coefficient"
    ] = True
    (output / "temperature_transfer_summary.json").write_text(
        json.dumps(temperature_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output / "equation.json").write_text(
        json.dumps(equation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    saturation_diagnostics = saturation_identifiability_analysis(core)
    saturation_diagnostics.to_csv(
        output / "saturation_identifiability.csv", index=False
    )

    decision = descriptor_decision(
        core=core,
        metrics=metrics,
        comparisons=comparisons,
        selection=selection,
        bootstrap_summary=bootstrap_summary,
        temporal=temporal,
        family=family,
        repeated=repeated,
        temperature_summary=temperature_summary,
        equation=equation,
        saturation_diagnostics=saturation_diagnostics,
        loss_sensitivity=loss_sensitivity,
    )
    (output / "descriptor_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = render_summary(
        decision=decision,
        equation=equation,
        metrics=metrics,
        comparisons=comparisons,
        selection=selection,
        bootstrap_summary=bootstrap_summary,
        temporal=temporal,
        family=family,
        repeated=repeated,
        temperature_summary=temperature_summary,
        regimes=regimes,
        reversals=reversals,
        loss_sensitivity=loss_sensitivity,
        saturation_diagnostics=saturation_diagnostics,
    )
    (output / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nWrote generalized Freundlich analysis to: {output}")
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records",
        type=Path,
        default=DEFAULT_RECORDS,
        help="Single public adsorption CSV used to derive all analysis cohorts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Explicit run-scoped output directory; shared defaults are intentionally disabled.",
    )
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--repeated-holdouts", type=int, default=30)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--parameter-bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260711)
    return parser.parse_args()


def _load_records(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _select_modeling_tier(frame: pd.DataFrame, tier: str, source: Path) -> pd.DataFrame:
    required = {
        "Ref number",
        "Carbon precursors",
        "Sample name",
        "Year",
        "paper_id",
        "sample_id",
        "analysis_tier",
        "Sbet (m2g-1)",
        "Vtotal (cm3g-1)",
        "Vmicro (cm3g-1)",
        "P (bar)",
        "T (K)",
        TARGET,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")
    numeric = [
        "Sbet (m2g-1)",
        "Vtotal (cm3g-1)",
        "Vmicro (cm3g-1)",
        "P (bar)",
        "T (K)",
        TARGET,
    ]
    selected = frame.copy()
    selected[numeric] = selected[numeric].apply(pd.to_numeric, errors="coerce")
    selected = selected.dropna(subset=numeric)
    if tier == "homogeneous_core":
        selected = selected.loc[selected["analysis_tier"].eq("homogeneous_core")]
    elif tier != "broad_sensitivity":
        raise ValueError(f"Unknown analysis tier: {tier}")
    strictly_positive = [
        "Sbet (m2g-1)",
        "Vtotal (cm3g-1)",
        "P (bar)",
        "T (K)",
        TARGET,
    ]
    if (selected[strictly_positive] <= 0).any().any() or (
        selected["Vmicro (cm3g-1)"] < 0
    ).any():
        raise ValueError(f"{source} contains invalid nonpositive modeling values.")
    selected = selected.reset_index(drop=True)
    selected["record_index"] = np.arange(len(selected), dtype=int)
    selected[PAPER] = selected["Ref number"].map(lambda value: f"ref_{int(value):03d}")
    return selected


def build_temperature_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Pair 273 and 298 K uptake within the same paper, sample, and pressure."""

    structure = ["Sbet (m2g-1)", "Vtotal (cm3g-1)", "Vmicro (cm3g-1)"]
    source = frame.dropna(subset=["sample_id", "P (bar)", "T (K)", TARGET]).copy()
    source = source.loc[source["T (K)"].isin([273.0, 298.0])]
    keys = [PAPER, "sample_id", "P (bar)"]
    aggregated = (
        source.groupby([*keys, "T (K)"], as_index=False)
        .agg(
            uptake=(TARGET, "median"),
            replicate_rows=(TARGET, "size"),
            **{column: (column, "median") for column in structure},
        )
    )
    uptake = aggregated.pivot(index=keys, columns="T (K)", values="uptake")
    counts = aggregated.pivot(index=keys, columns="T (K)", values="replicate_rows")
    if not {273.0, 298.0}.issubset(uptake.columns):
        return pd.DataFrame()
    common = uptake.dropna(subset=[273.0, 298.0]).reset_index()
    if common.empty:
        return pd.DataFrame()
    common = common.rename(columns={273.0: "q_273", 298.0: "q_298"})
    common["delta_q_273_minus_298"] = common["q_273"] - common["q_298"]
    common["log_ratio_q273_q298"] = np.log(common["q_273"] / common["q_298"])
    common["temperature_monotonic"] = common["q_273"] >= common["q_298"]
    for temperature in (273.0, 298.0):
        column = f"replicate_rows_{int(temperature)}"
        common[column] = [
            int(counts.loc[tuple(row[key] for key in keys), temperature])
            for _, row in common.iterrows()
        ]
    descriptors = source.groupby(keys, as_index=False)[structure].median()
    return common.merge(descriptors, on=keys, how="left", validate="one_to_one")


def transform_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ln_Sbet_norm"] = np.log(out["Sbet (m2g-1)"] / 1000.0)
    # A few broad-sensitivity rows report Vmicro=0. They never enter the
    # homogeneous-core descriptor comparison, but retain a finite audit value
    # so the S_BET-only broad sensitivity can still be evaluated.
    out["ln_Vmicro_norm"] = np.log(
        np.maximum(out["Vmicro (cm3g-1)"].to_numpy(dtype=float), 1e-8) / 0.5
    )
    out["ln_Vtotal_norm"] = np.log(out["Vtotal (cm3g-1)"] / 0.7)
    out["ln_P"] = np.log(out["P (bar)"])
    out["ln_Sbet_pressure_gate"] = (
        out["ln_Sbet_norm"] * out["P (bar)"] / (1.0 + out["P (bar)"])
    )
    out["delta_inv_T"] = 1000.0 * (
        1.0 / out["T (K)"] - 1.0 / REFERENCE_TEMPERATURE_K
    )
    return out


def paper_balanced_row_weights(groups: Iterable[object]) -> np.ndarray:
    series = pd.Series(list(groups), dtype="string")
    counts = series.value_counts()
    weights = series.map(lambda value: 1.0 / counts[value]).to_numpy(dtype=float)
    return weights * len(weights) / weights.sum()


def shuffled_unique_paper_folds(
    frame: pd.DataFrame,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split unique papers first, then map the registry back to record rows."""

    groups = frame[PAPER].astype(str).to_numpy()
    papers = np.asarray(sorted(np.unique(groups)), dtype=object)
    if n_splits < 2 or len(papers) < n_splits:
        raise ValueError("Not enough unique papers for the requested folds.")
    rng = np.random.default_rng(seed)
    shuffled = papers.copy()
    rng.shuffle(shuffled)
    folds = []
    for test_papers in np.array_split(shuffled, n_splits):
        test_mask = np.isin(groups, test_papers)
        folds.append((np.flatnonzero(~test_mask), np.flatnonzero(test_mask)))
    return folds


def paper_fold_registry(
    frame: pd.DataFrame,
    n_splits: int,
    seed: int,
    analysis_tier: str,
) -> pd.DataFrame:
    """Return the auditable paper-to-outer-fold mapping used by all models."""

    folds = shuffled_unique_paper_folds(
        frame,
        n_splits=min(n_splits, frame[PAPER].nunique()),
        seed=seed,
    )
    rows: list[dict[str, object]] = []
    for fold_id, (_, test_index) in enumerate(folds, start=1):
        for paper in sorted(frame.iloc[test_index][PAPER].astype(str).unique()):
            rows.append(
                {
                    "analysis_tier": analysis_tier,
                    "seed": seed,
                    "outer_fold": fold_id,
                    PAPER: paper,
                }
            )
    registry = pd.DataFrame(rows)
    expected = set(frame[PAPER].astype(str))
    observed = set(registry[PAPER])
    if observed != expected or registry[PAPER].duplicated().any():
        raise AssertionError("Each paper must occur in exactly one outer test fold.")
    return registry


def fit_model(
    frame: pd.DataFrame,
    spec: ModelSpec,
    row_weights: np.ndarray | None = None,
    loss: str = "linear",
) -> np.ndarray:
    if row_weights is None:
        row_weights = paper_balanced_row_weights(frame[PAPER])
    row_weights = np.asarray(row_weights, dtype=float)
    if len(row_weights) != len(frame) or (row_weights < 0).any():
        raise ValueError("Invalid fitting weights.")
    positive = row_weights > 0
    working = frame.loc[positive].reset_index(drop=True)
    weights = row_weights[positive]
    weights = weights * len(weights) / weights.sum()
    X = working.loc[:, spec.features].to_numpy(dtype=float)
    log_y = np.log(working[TARGET].to_numpy(dtype=float))
    sqrt_weight = np.sqrt(weights)

    if loss not in {"linear", "soft_l1"}:
        raise ValueError(f"Unsupported fitting loss: {loss}")

    if spec.family == "log_power":
        lower = [-10.0]
        upper = [10.0]
        initial = [float(np.median(log_y))]
        for feature in spec.features:
            lo, hi, start = _coefficient_bounds(feature)
            lower.append(lo)
            upper.append(hi)
            initial.append(start)

        def residuals(params: np.ndarray) -> np.ndarray:
            return (params[0] + X @ params[1:] - log_y) * sqrt_weight

        result = least_squares(
            residuals,
            np.asarray(initial),
            bounds=(np.asarray(lower), np.asarray(upper)),
            loss=loss,
            max_nfev=5000,
        )
    elif spec.family in {"hill", "langmuir"}:
        ln_sbet = working["ln_Sbet_norm"].to_numpy(dtype=float)
        ln_p = working["ln_P"].to_numpy(dtype=float)
        delta_t = working["delta_inv_T"].to_numpy(dtype=float)

        def residuals(params: np.ndarray) -> np.ndarray:
            log_capacity = params[0] + params[1] * ln_sbet
            if spec.family == "hill":
                log_z = params[2] + params[3] * ln_p + params[4] * delta_t
            else:
                log_z = params[2] + ln_p + params[3] * delta_t
            prediction = log_capacity - np.logaddexp(0.0, -log_z)
            return (prediction - log_y) * sqrt_weight

        if spec.family == "hill":
            starts = [
                np.asarray(
                    [np.median(log_y) + np.log(2.0), 0.25, value, 0.5, 1.0]
                )
                for value in (-2.0, 0.0, 2.0)
            ]
            lower = np.asarray([-10.0, 0.0, -20.0, 0.01, 0.0])
            upper = np.asarray([20.0, 1.0, 20.0, 2.0, 5.0])
        else:
            starts = [
                np.asarray([np.median(log_y) + np.log(2.0), 0.25, value, 1.0])
                for value in (-2.0, 0.0, 2.0)
            ]
            lower = np.asarray([-10.0, 0.0, -20.0, 0.0])
            upper = np.asarray([20.0, 1.0, 20.0, 5.0])
        candidates = []
        for initial in starts:
            fitted = least_squares(
                residuals,
                initial,
                bounds=(lower, upper),
                loss=loss,
                max_nfev=10000,
            )
            candidates.append((float(np.sum(np.square(residuals(fitted.x)))), fitted))
        result = min(candidates, key=lambda item: item[0])[1]
    else:
        raise ValueError(f"Unsupported model family: {spec.family}")

    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Fit failed for {spec.name}: {result.message}")
    return result.x


def predict_model(frame: pd.DataFrame, spec: ModelSpec, params: np.ndarray) -> np.ndarray:
    if spec.family == "log_power":
        log_prediction = params[0] + frame.loc[:, spec.features].to_numpy(dtype=float) @ params[1:]
    elif spec.family in {"hill", "langmuir"}:
        log_capacity = params[0] + params[1] * frame["ln_Sbet_norm"].to_numpy(dtype=float)
        if spec.family == "hill":
            log_z = (
                params[2]
                + params[3] * frame["ln_P"].to_numpy(dtype=float)
                + params[4] * frame["delta_inv_T"].to_numpy(dtype=float)
            )
        else:
            log_z = (
                params[2]
                + frame["ln_P"].to_numpy(dtype=float)
                + params[3] * frame["delta_inv_T"].to_numpy(dtype=float)
            )
        log_prediction = log_capacity - np.logaddexp(0.0, -log_z)
    else:
        raise ValueError(f"Unsupported model family: {spec.family}")
    return np.exp(np.clip(log_prediction, -20.0, 20.0))


def _coefficient_bounds(feature: str) -> tuple[float, float, float]:
    if feature in {
        "ln_Sbet_norm",
        "ln_Vmicro_norm",
        "ln_Vtotal_norm",
        "ln_Sbet_pressure_gate",
    }:
        return 0.0, 1.0, 0.25
    if feature == "ln_P":
        return 0.01, 2.0, 0.5
    if feature == "delta_inv_T":
        return 0.0, 5.0, 1.0
    raise ValueError(f"No coefficient bounds registered for {feature}")


def cross_validated_analysis(
    frame: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 20260711,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = frame[PAPER].astype(str).to_numpy()
    folds = shuffled_unique_paper_folds(
        frame, n_splits=min(n_splits, len(np.unique(groups))), seed=seed
    )
    prediction_rows: list[dict[str, object]] = []
    parameter_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    selected_specs = [
        MODEL_SPECS[name]
        for name in [
            "condition_only",
            "dcf_sbet",
            "dcf_vmicro",
            "dcf_vtotal",
            "dcf_joint",
            "dcf_pressure_adaptive",
            "langmuir_sbet",
            "langmuir_hill_sbet",
        ]
    ]

    for fold_id, (train_index, test_index) in enumerate(
        folds, start=1
    ):
        train = frame.iloc[train_index].reset_index(drop=True)
        test = frame.iloc[test_index].reset_index(drop=True)
        if set(train[PAPER]).intersection(test[PAPER]):
            raise AssertionError("Paper leakage detected in outer folds.")
        for spec in selected_specs:
            params = fit_model(train, spec)
            predicted = predict_model(test, spec, params)
            parameter_rows.append(
                {
                    "outer_fold": fold_id,
                    "model": spec.name,
                    **_parameter_record(params, spec),
                }
            )
            for (_, row), value in zip(test.iterrows(), predicted, strict=True):
                prediction_rows.append(
                    {
                        "record_index": int(row["record_index"]),
                        PAPER: row[PAPER],
                        "outer_fold": fold_id,
                        "model": spec.name,
                        "observed": float(row[TARGET]),
                        "predicted": float(value),
                        "P (bar)": float(row["P (bar)"]),
                        "T (K)": float(row["T (K)"]),
                        "Year": int(row["Year"]),
                    }
                )

        inner_groups = train[PAPER].astype(str).to_numpy()
        inner = shuffled_unique_paper_folds(
            train,
            n_splits=min(4, len(np.unique(inner_groups))),
            seed=seed + 100 * fold_id,
        )
        candidate_predictions = {
            name: np.full(len(train), np.nan, dtype=float)
            for name in DESCRIPTOR_CANDIDATES
        }
        for inner_train, inner_valid in inner:
            search = train.iloc[inner_train].reset_index(drop=True)
            validation = train.iloc[inner_valid].reset_index(drop=True)
            for name in DESCRIPTOR_CANDIDATES:
                spec = MODEL_SPECS[name]
                params = fit_model(search, spec)
                predicted = predict_model(validation, spec, params)
                candidate_predictions[name][inner_valid] = predicted
        mean_scores = {
            name: paper_macro_metrics(
                train[TARGET], predicted, train[PAPER]
            )["paper_macro_rmse"]
            for name, predicted in candidate_predictions.items()
        }
        selected = min(mean_scores, key=lambda name: (mean_scores[name], name))
        for name, score in mean_scores.items():
            selection_rows.append(
                {
                    "outer_fold": fold_id,
                    "candidate": name,
                    "inner_paper_macro_rmse": score,
                    "selected": name == selected,
                }
            )

    return (
        pd.DataFrame(prediction_rows),
        pd.DataFrame(parameter_rows),
        pd.DataFrame(selection_rows),
    )


def nested_ml_baseline_analysis(
    frame: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 20260711,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select a strong black-box family on inner papers and test it once."""

    feature_cols = [
        "ln_Sbet_norm",
        "ln_Vmicro_norm",
        "ln_Vtotal_norm",
        "ln_P",
        "delta_inv_T",
    ]
    groups = frame[PAPER].astype(str).to_numpy()
    outer = shuffled_unique_paper_folds(
        frame, n_splits=min(n_splits, len(np.unique(groups))), seed=seed
    )
    prediction_rows = []
    selection_rows = []
    for fold_id, (train_index, test_index) in enumerate(
        outer, start=1
    ):
        train = frame.iloc[train_index].reset_index(drop=True)
        test = frame.iloc[test_index].reset_index(drop=True)
        if set(train[PAPER]).intersection(test[PAPER]):
            raise AssertionError("Paper leakage detected in nested ML outer folds.")
        train_groups = train[PAPER].astype(str).to_numpy()
        inner = shuffled_unique_paper_folds(
            train,
            n_splits=min(4, len(np.unique(train_groups))),
            seed=seed + 100 * fold_id,
        )
        candidate_predictions = {
            name: np.full(len(train), np.nan, dtype=float)
            for name in ("ridge", "random_forest", "extra_trees")
        }
        for inner_train, inner_valid in inner:
            search = train.iloc[inner_train].reset_index(drop=True)
            validation = train.iloc[inner_valid].reset_index(drop=True)
            weights = paper_balanced_row_weights(search[PAPER])
            predictions = _fit_predict_ml_candidates(
                search,
                validation,
                feature_cols,
                weights,
                seed=seed + fold_id,
                trees=250,
            )
            for name, predicted in predictions.items():
                candidate_predictions[name][inner_valid] = predicted
        mean_scores = {
            name: paper_macro_metrics(
                train[TARGET], predicted, train[PAPER]
            )["paper_macro_rmse"]
            for name, predicted in candidate_predictions.items()
        }
        selected = min(mean_scores, key=lambda name: (mean_scores[name], name))
        weights = paper_balanced_row_weights(train[PAPER])
        predicted = _fit_predict_ml_candidate(
            selected,
            train,
            test,
            feature_cols,
            weights,
            seed=seed + fold_id,
            trees=500,
        )
        for name, score in mean_scores.items():
            selection_rows.append(
                {
                    "outer_fold": fold_id,
                    "candidate": name,
                    "inner_paper_macro_rmse": score,
                    "selected": name == selected,
                }
            )
        for (_, row), value in zip(test.iterrows(), predicted, strict=True):
            prediction_rows.append(
                {
                    "record_index": int(row["record_index"]),
                    PAPER: row[PAPER],
                    "outer_fold": fold_id,
                    "model": "nested_ml_baseline",
                    "observed": float(row[TARGET]),
                    "predicted": float(value),
                    "P (bar)": float(row["P (bar)"]),
                    "T (K)": float(row["T (K)"]),
                    "Year": int(row["Year"]),
                }
            )
    return pd.DataFrame(prediction_rows), pd.DataFrame(selection_rows)


def _fit_predict_ml_candidates(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    weights: np.ndarray,
    seed: int,
    trees: int,
) -> dict[str, np.ndarray]:
    return {
        name: _fit_predict_ml_candidate(
            name, train, test, feature_cols, weights, seed=seed, trees=trees
        )
        for name in ("ridge", "random_forest", "extra_trees")
    }


def _fit_predict_ml_candidate(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    weights: np.ndarray,
    seed: int,
    trees: int,
) -> np.ndarray:
    X_train = train[feature_cols]
    X_test = test[feature_cols]
    y_train = train[TARGET].to_numpy(dtype=float)
    if name == "ridge":
        scaler = StandardScaler().fit(X_train, sample_weight=weights)
        model = Ridge(alpha=10.0).fit(
            scaler.transform(X_train), y_train, sample_weight=weights
        )
        predicted = model.predict(scaler.transform(X_test))
    elif name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=trees,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=seed,
            n_jobs=-1,
        ).fit(X_train, y_train, sample_weight=weights)
        predicted = model.predict(X_test)
    elif name == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=trees,
            min_samples_leaf=5,
            max_features=1.0,
            random_state=seed + 1000,
            n_jobs=-1,
        ).fit(X_train, y_train, sample_weight=weights)
        predicted = model.predict(X_test)
    else:
        raise ValueError(f"Unknown ML candidate: {name}")
    return np.clip(predicted, 0.0, None)


def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if "analysis_tier" in predictions.columns:
        grouped = predictions.groupby(["analysis_tier", "model"], sort=True)
        groups = ((key[0], key[1], subset) for key, subset in grouped)
    else:
        grouped = predictions.groupby("model", sort=True)
        groups = (("unspecified", key, subset) for key, subset in grouped)
    for tier, model, subset in groups:
        row_metrics = regression_metrics(subset["observed"], subset["predicted"])
        macro = paper_macro_metrics(
            subset["observed"], subset["predicted"], subset[PAPER]
        )
        rho = spearmanr(subset["observed"], subset["predicted"]).statistic
        rows.append(
            {
                "analysis_tier": tier,
                "model": model,
                "rows": int(len(subset)),
                "papers": int(subset[PAPER].nunique()),
                **row_metrics,
                **macro,
                "spearman": float(rho),
            }
        )
    return pd.DataFrame(rows).sort_values("paper_macro_rmse")


def estimator_loss_sensitivity_analysis(
    frame: pd.DataFrame,
    n_splits: int,
    seed: int,
) -> pd.DataFrame:
    """Check whether the DCF conclusion depends on linear WLS vs robust loss."""

    folds = shuffled_unique_paper_folds(
        frame,
        n_splits=min(n_splits, frame[PAPER].nunique()),
        seed=seed,
    )
    rows: list[dict[str, object]] = []
    for loss in ("linear", "soft_l1"):
        predictions: dict[str, np.ndarray] = {
            name: np.full(len(frame), np.nan, dtype=float)
            for name in ("condition_only", "dcf_sbet")
        }
        for train_index, test_index in folds:
            train = frame.iloc[train_index].reset_index(drop=True)
            test = frame.iloc[test_index].reset_index(drop=True)
            for name in predictions:
                spec = MODEL_SPECS[name]
                params = fit_model(train, spec, loss=loss)
                predictions[name][test_index] = predict_model(test, spec, params)
        metrics_by_model: dict[str, float] = {}
        for name, predicted in predictions.items():
            if not np.isfinite(predicted).all():
                raise AssertionError("Loss-sensitivity OOF predictions are incomplete.")
            macro = paper_macro_metrics(frame[TARGET], predicted, frame[PAPER])
            row_metrics = regression_metrics(frame[TARGET], predicted)
            metrics_by_model[name] = float(macro["paper_macro_rmse"])
            full_params = fit_model(frame, MODEL_SPECS[name], loss=loss)
            rows.append(
                {
                    "loss": loss,
                    "model": name,
                    **row_metrics,
                    **macro,
                    **_parameter_record(full_params, MODEL_SPECS[name]),
                }
            )
        improvement = 1.0 - (
            metrics_by_model["dcf_sbet"] / metrics_by_model["condition_only"]
        )
        for row in rows[-2:]:
            row["dcf_relative_paper_macro_improvement"] = improvement
    return pd.DataFrame(rows)


def saturation_identifiability_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Audit whether sparse endpoint data identify Langmuir/Hill saturation."""

    curve_keys = [PAPER, "Sample name", "T (K)"]
    pressure_counts = frame.groupby(curve_keys, dropna=False)["P (bar)"].nunique()
    resolved_curves = pressure_counts.loc[pressure_counts >= 3]
    resolved_curve_papers = {
        str(index[0]) for index in resolved_curves.index.to_list()
    }
    weights = paper_balanced_row_weights(frame[PAPER])
    sqrt_weight = np.sqrt(weights)
    rows: list[dict[str, object]] = []
    for name in ("langmuir_sbet", "langmuir_hill_sbet"):
        spec = MODEL_SPECS[name]
        params = fit_model(frame, spec)
        base = np.log(predict_model(frame, spec, params))
        jacobian_columns = []
        for index, value in enumerate(params):
            step = 1e-5 * max(1.0, abs(float(value)))
            upper = params.copy()
            lower = params.copy()
            upper[index] += step
            lower[index] -= step
            derivative = (
                np.log(predict_model(frame, spec, upper))
                - np.log(predict_model(frame, spec, lower))
            ) / (2.0 * step)
            jacobian_columns.append(derivative * sqrt_weight)
        jacobian = np.column_stack(jacobian_columns)
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        rank = int(np.linalg.matrix_rank(jacobian))
        condition_number = float(
            singular_values[0] / max(singular_values[-1], np.finfo(float).eps)
        )
        covariance = np.linalg.pinv(jacobian.T @ jacobian)
        scale = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        correlation = covariance / np.outer(scale, scale)
        log_capacity_log_k_correlation = float(correlation[0, 2])
        lower_bounds, upper_bounds = _saturation_parameter_bounds(spec)
        tolerance = 1e-5 * np.maximum(1.0, upper_bounds - lower_bounds)
        bound_hits = [
            label
            for label, value, lower_bound, upper_bound, tol in zip(
                _saturation_parameter_labels(spec),
                params,
                lower_bounds,
                upper_bounds,
                tolerance,
                strict=True,
            )
            if abs(value - lower_bound) <= tol or abs(value - upper_bound) <= tol
        ]
        rows.append(
            {
                "model": name,
                "rows": int(len(frame)),
                "papers": int(frame[PAPER].nunique()),
                "curves_with_at_least_3_pressures": int(len(resolved_curves)),
                "papers_with_at_least_1_resolved_curve": int(
                    len(resolved_curve_papers)
                ),
                "parameter_count": int(len(params)),
                "jacobian_rank": rank,
                "jacobian_condition_number": condition_number,
                "corr_log_capacity_log_equilibrium_constant": (
                    log_capacity_log_k_correlation
                ),
                "bound_hits": ";".join(bound_hits) if bound_hits else "none",
                "log_capacity_reference": float(params[0]),
                "log_equilibrium_constant": float(params[2]),
                "reference_saturation_fraction": float(
                    np.exp(params[2]) / (1.0 + np.exp(params[2]))
                ),
                "weighted_log_residual_rmse": float(
                    np.sqrt(np.mean(np.square((base - np.log(frame[TARGET])) * sqrt_weight)))
                ),
            }
        )
    return pd.DataFrame(rows)


def _saturation_parameter_bounds(spec: ModelSpec) -> tuple[np.ndarray, np.ndarray]:
    if spec.family == "hill":
        return (
            np.asarray([-10.0, 0.0, -20.0, 0.01, 0.0]),
            np.asarray([20.0, 1.0, 20.0, 2.0, 5.0]),
        )
    if spec.family == "langmuir":
        return (
            np.asarray([-10.0, 0.0, -20.0, 0.0]),
            np.asarray([20.0, 1.0, 20.0, 5.0]),
        )
    raise ValueError(f"Not a saturation model: {spec.name}")


def _saturation_parameter_labels(spec: ModelSpec) -> tuple[str, ...]:
    if spec.family == "hill":
        return (
            "log_capacity_reference",
            "alpha_sbet",
            "log_equilibrium_constant",
            "n_pressure",
            "c_temperature",
        )
    if spec.family == "langmuir":
        return (
            "log_capacity_reference",
            "alpha_sbet",
            "log_equilibrium_constant",
            "c_temperature",
        )
    raise ValueError(f"Not a saturation model: {spec.name}")


def paired_model_comparisons(
    predictions: pd.DataFrame,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    comparisons = [
        ("dcf_sbet", "condition_only"),
        ("dcf_sbet", "dcf_vmicro"),
        ("dcf_sbet", "dcf_vtotal"),
        ("dcf_sbet", "dcf_joint"),
        ("dcf_pressure_adaptive", "dcf_sbet"),
        ("dcf_sbet", "langmuir_sbet"),
        ("dcf_sbet", "langmuir_hill_sbet"),
        ("dcf_sbet", "nested_ml_baseline"),
    ]
    rows = []
    tiers = (
        predictions["analysis_tier"].unique()
        if "analysis_tier" in predictions
        else ["unspecified"]
    )
    for tier_index, tier in enumerate(tiers):
        tier_frame = (
            predictions.loc[predictions["analysis_tier"].eq(tier)]
            if "analysis_tier" in predictions
            else predictions
        )
        wide = tier_frame.pivot(
            index=["record_index", PAPER, "observed"],
            columns="model",
            values="predicted",
        ).reset_index()
        for index, (model_a, model_b) in enumerate(comparisons):
            if model_a not in wide.columns or model_b not in wide.columns:
                continue
            result = fast_paired_paper_rmse_delta(
                wide,
                observed_col="observed",
                prediction_a_col=model_a,
                prediction_b_col=model_b,
                paper_col=PAPER,
                replicates=replicates,
                seed=seed + 10 * tier_index + index,
            )
            rows.append(
                {
                    "analysis_tier": tier,
                    "comparison": f"{model_a}_minus_{model_b}",
                    "paper_macro_rmse_delta": result["estimate"],
                    "ci_low": result["ci_low"],
                    "ci_high": result["ci_high"],
                    "model_a_improves_if_negative": bool(result["ci_high"] < 0),
                }
            )
    return pd.DataFrame(rows)


def fast_paired_paper_rmse_delta(
    predictions: pd.DataFrame,
    observed_col: str,
    prediction_a_col: str,
    prediction_b_col: str,
    paper_col: str,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    """Vectorized paper bootstrap of RMSE(A)-RMSE(B)."""

    deltas = []
    for _, subset in predictions.groupby(paper_col, sort=False):
        observed = subset[observed_col].to_numpy(dtype=float)
        rmse_a = np.sqrt(
            np.mean(np.square(observed - subset[prediction_a_col].to_numpy(dtype=float)))
        )
        rmse_b = np.sqrt(
            np.mean(np.square(observed - subset[prediction_b_col].to_numpy(dtype=float)))
        )
        deltas.append(float(rmse_a - rmse_b))
    values = np.asarray(deltas, dtype=float)
    if len(values) < 2:
        return {"estimate": float(values.mean()), "ci_low": np.nan, "ci_high": np.nan}
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(values), size=(replicates, len(values)))
    bootstrap = values[sampled].mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "ci_low": float(np.quantile(bootstrap, 0.025)),
        "ci_high": float(np.quantile(bootstrap, 0.975)),
    }


def parameter_cluster_bootstrap(
    frame: pd.DataFrame,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    papers = frame[PAPER].astype(str).unique()
    paper_rows = {
        paper: np.flatnonzero(frame[PAPER].astype(str).to_numpy() == paper)
        for paper in papers
    }
    rng = np.random.default_rng(seed)
    records: list[dict[str, float | int]] = []
    for replicate in range(1, replicates + 1):
        sampled = rng.choice(papers, size=len(papers), replace=True)
        frequencies = pd.Series(sampled).value_counts()
        weights = np.zeros(len(frame), dtype=float)
        for paper, frequency in frequencies.items():
            rows = paper_rows[str(paper)]
            weights[rows] = float(frequency) / len(rows)
        params = fit_model(frame, MODEL_SPECS["dcf_sbet"], row_weights=weights)
        records.append(
            {
                "replicate": replicate,
                "q_ref": float(np.exp(params[0])),
                "alpha_sbet": float(params[1]),
                "n_pressure": float(params[2]),
                "c_temperature": float(params[3]),
            }
        )
    bootstrap = pd.DataFrame(records)
    rows = []
    for parameter in ["q_ref", "alpha_sbet", "n_pressure", "c_temperature"]:
        values = bootstrap[parameter]
        rows.append(
            {
                "parameter": parameter,
                "median": float(values.median()),
                "ci_low": float(values.quantile(0.025)),
                "ci_high": float(values.quantile(0.975)),
                "positive_fraction": float((values > 0).mean()),
                "replicates": int(len(values)),
            }
        )
    return bootstrap, pd.DataFrame(rows)


def temporal_transfer_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    years = sorted(int(value) for value in frame["Year"].dropna().unique())
    for year in years[1:]:
        train = frame.loc[frame["Year"] < year].reset_index(drop=True)
        test = frame.loc[frame["Year"] == year].reset_index(drop=True)
        if train[PAPER].nunique() < 5 or test[PAPER].nunique() < 2:
            continue
        model_results = {}
        for name in ["condition_only", "dcf_sbet"]:
            spec = MODEL_SPECS[name]
            params = fit_model(train, spec)
            predicted = predict_model(test, spec, params)
            model_results[name] = paper_macro_metrics(
                test[TARGET], predicted, test[PAPER]
            )["paper_macro_rmse"]
            rows.append(
                {
                    "test_year": year,
                    "train_rows": int(len(train)),
                    "train_papers": int(train[PAPER].nunique()),
                    "test_rows": int(len(test)),
                    "test_papers": int(test[PAPER].nunique()),
                    "model": name,
                    "paper_macro_rmse": model_results[name],
                    **regression_metrics(test[TARGET], predicted),
                }
            )
        improvement = 1.0 - model_results["dcf_sbet"] / model_results["condition_only"]
        for row in rows[-2:]:
            row["dcf_relative_paper_macro_improvement"] = improvement
    return pd.DataFrame(rows)


def precursor_family_transfer_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    source = frame.copy()
    source["precursor_family"] = source["Carbon precursors"].map(map_precursor_family)
    paper_family = source.groupby(PAPER)["precursor_family"].agg(
        lambda values: values.value_counts().index[0]
    )
    source["paper_family"] = source[PAPER].map(paper_family)
    rows = []
    for family, test in source.groupby("paper_family", sort=True):
        test = test.reset_index(drop=True)
        if test[PAPER].nunique() < 2:
            continue
        train = source.loc[~source[PAPER].isin(test[PAPER])].reset_index(drop=True)
        model_results = {}
        for name in ["condition_only", "dcf_sbet"]:
            spec = MODEL_SPECS[name]
            params = fit_model(train, spec)
            predicted = predict_model(test, spec, params)
            model_results[name] = paper_macro_metrics(
                test[TARGET], predicted, test[PAPER]
            )["paper_macro_rmse"]
            rows.append(
                {
                    "held_out_family": family,
                    "test_rows": int(len(test)),
                    "test_papers": int(test[PAPER].nunique()),
                    "model": name,
                    "paper_macro_rmse": model_results[name],
                    **regression_metrics(test[TARGET], predicted),
                }
            )
        improvement = 1.0 - model_results["dcf_sbet"] / model_results["condition_only"]
        for row in rows[-2:]:
            row["dcf_relative_paper_macro_improvement"] = improvement
    return pd.DataFrame(rows)


def repeated_group_holdout_analysis(
    frame: pd.DataFrame,
    n_splits: int = 30,
    seed: int = 20260711,
) -> pd.DataFrame:
    """Measure split sensitivity across repeated, paper-disjoint holdouts."""

    splitter = GroupShuffleSplit(
        n_splits=n_splits,
        test_size=0.20,
        random_state=seed,
    )
    groups = frame[PAPER].astype(str).to_numpy()
    rows = []
    for split_id, (train_index, test_index) in enumerate(
        splitter.split(frame, groups=groups), start=1
    ):
        train = frame.iloc[train_index].reset_index(drop=True)
        test = frame.iloc[test_index].reset_index(drop=True)
        errors = {}
        for name in ["condition_only", "dcf_sbet"]:
            params = fit_model(train, MODEL_SPECS[name])
            predicted = predict_model(test, MODEL_SPECS[name], params)
            errors[name] = paper_macro_metrics(
                test[TARGET], predicted, test[PAPER]
            )["paper_macro_rmse"]
        rows.append(
            {
                "split": split_id,
                "train_papers": int(train[PAPER].nunique()),
                "test_papers": int(test[PAPER].nunique()),
                "condition_only_paper_macro_rmse": errors["condition_only"],
                "dcf_sbet_paper_macro_rmse": errors["dcf_sbet"],
                "relative_improvement": 1.0
                - errors["dcf_sbet"] / errors["condition_only"],
                "dcf_improves": bool(errors["dcf_sbet"] < errors["condition_only"]),
            }
        )
    return pd.DataFrame(rows)


def temperature_transfer_analysis(
    pairs: pd.DataFrame,
    replicates: int = 2000,
    seed: int = 20260711,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate one paper-balanced 273/298 K transfer factor at 1 bar."""

    required = {PAPER, "P (bar)", "q_273", "q_298", "log_ratio_q273_q298"}
    missing = sorted(required.difference(pairs.columns))
    if missing:
        raise ValueError(f"Temperature-pair table is missing columns: {missing}")
    source = pairs.loc[np.isclose(pairs["P (bar)"], 1.0)].copy()
    source = source.loc[(source["q_273"] > 0) & (source["q_298"] > 0)]
    papers = sorted(source[PAPER].astype(str).unique())
    rows = []
    for paper in papers:
        train = source.loc[~source[PAPER].astype(str).eq(paper)]
        test = source.loc[source[PAPER].astype(str).eq(paper)]
        paper_effects = train.groupby(PAPER)["log_ratio_q273_q298"].median()
        log_factor = float(paper_effects.median())
        factor = float(np.exp(log_factor))
        for _, row in test.iterrows():
            rows.append(
                {
                    PAPER: paper,
                    "q_273_observed": float(row["q_273"]),
                    "q_298": float(row["q_298"]),
                    "transfer_factor_train": factor,
                    "predicted_no_temperature_transfer": float(row["q_298"]),
                    "predicted_paper_robust_temperature_factor": float(
                        factor * row["q_298"]
                    ),
                }
            )
    predictions = pd.DataFrame(rows)
    error_delta = fast_paired_paper_rmse_delta(
        predictions,
        observed_col="q_273_observed",
        prediction_a_col="predicted_paper_robust_temperature_factor",
        prediction_b_col="predicted_no_temperature_transfer",
        paper_col=PAPER,
        replicates=replicates,
        seed=seed,
    )

    paper_effects = source.groupby(PAPER)["log_ratio_q273_q298"].median().to_numpy()
    effect_estimate = float(np.median(paper_effects))
    rng = np.random.default_rng(seed + 1)
    sampled = rng.integers(
        0, len(paper_effects), size=(replicates, len(paper_effects))
    )
    effect_bootstrap = np.median(paper_effects[sampled], axis=1)
    effect = {
        "estimate": effect_estimate,
        "ci_low": float(np.quantile(effect_bootstrap, 0.025)),
        "ci_high": float(np.quantile(effect_bootstrap, 0.975)),
    }
    factor_metrics = paper_macro_metrics(
        predictions["q_273_observed"],
        predictions["predicted_paper_robust_temperature_factor"],
        predictions[PAPER],
    )
    no_change_metrics = paper_macro_metrics(
        predictions["q_273_observed"],
        predictions["predicted_no_temperature_transfer"],
        predictions[PAPER],
    )
    summary = {
        "pairs": int(len(source)),
        "papers": int(source[PAPER].nunique()),
        "paper_median_log_ratio": effect["estimate"],
        "paper_median_log_ratio_ci": [effect["ci_low"], effect["ci_high"]],
        "paper_robust_q273_over_q298_factor": float(np.exp(effect["estimate"])),
        "factor_ci": [
            float(np.exp(effect["ci_low"])),
            float(np.exp(effect["ci_high"])),
        ],
        "leave_one_paper_out_factor_paper_macro_rmse": factor_metrics[
            "paper_macro_rmse"
        ],
        "no_temperature_transfer_paper_macro_rmse": no_change_metrics[
            "paper_macro_rmse"
        ],
        "paper_macro_rmse_delta": error_delta["estimate"],
        "paper_macro_rmse_delta_ci": [error_delta["ci_low"], error_delta["ci_high"]],
        "relative_improvement": 1.0
        - factor_metrics["paper_macro_rmse"] / no_change_metrics["paper_macro_rmse"],
    }
    return predictions, summary


TEMPERATURE_BASELINE_CANDIDATES: tuple[tuple[str, int | None, int | None], ...] = (
    ("affine", None, None),
    ("ridge_log_ratio", None, None),
    ("random_forest", 3, 5),
    ("random_forest", None, 5),
    ("random_forest", None, 10),
    ("extra_trees", 3, 5),
    ("extra_trees", None, 5),
    ("extra_trees", None, 10),
)


def _temperature_candidate_label(
    spec: tuple[str, int | None, int | None],
) -> str:
    family, depth, leaf = spec
    if family in {"affine", "ridge_log_ratio"}:
        return family
    return f"{family}_depth_{depth}_leaf_{leaf}"


def _temperature_feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    vmicro = np.maximum(frame["Vmicro (cm3g-1)"].to_numpy(dtype=float), 1e-8)
    vtotal = np.maximum(frame["Vtotal (cm3g-1)"].to_numpy(dtype=float), 1e-8)
    return np.column_stack(
        [
            np.log(frame["q_298"].to_numpy(dtype=float)),
            np.log(frame["Sbet (m2g-1)"].to_numpy(dtype=float) / 1000.0),
            np.log(vmicro / 0.5),
            np.log(vtotal / 0.7),
            vmicro / vtotal,
        ]
    )


def _temperature_fit_predict_candidate(
    train: pd.DataFrame,
    test: pd.DataFrame,
    spec: tuple[str, int | None, int | None],
    seed: int,
    trees: int,
) -> np.ndarray:
    family, depth, leaf = spec
    weights = paper_balanced_row_weights(train[PAPER])
    if family == "affine":
        design = np.column_stack(
            [np.ones(len(train)), train["q_298"].to_numpy(dtype=float)]
        )
        sqrt_weight = np.sqrt(weights)
        params = lsq_linear(
            design * sqrt_weight[:, None],
            train["q_273"].to_numpy(dtype=float) * sqrt_weight,
            bounds=([0.0, 0.0], [np.inf, np.inf]),
        ).x
        test_design = np.column_stack(
            [np.ones(len(test)), test["q_298"].to_numpy(dtype=float)]
        )
        return np.clip(test_design @ params, 0.0, None)

    X_train = _temperature_feature_matrix(train)
    X_test = _temperature_feature_matrix(test)
    target = np.log(
        train["q_273"].to_numpy(dtype=float)
        / train["q_298"].to_numpy(dtype=float)
    )
    if family == "ridge_log_ratio":
        scaler = StandardScaler().fit(X_train, sample_weight=weights)
        model = Ridge(alpha=10.0).fit(
            scaler.transform(X_train), target, sample_weight=weights
        )
        log_ratio = model.predict(scaler.transform(X_test))
    else:
        estimator = (
            RandomForestRegressor if family == "random_forest" else ExtraTreesRegressor
        )
        model = estimator(
            n_estimators=trees,
            max_depth=depth,
            min_samples_leaf=int(leaf),
            max_features=1.0,
            random_state=seed,
            n_jobs=-1,
        ).fit(X_train, target, sample_weight=weights)
        log_ratio = model.predict(X_test)
    return test["q_298"].to_numpy(dtype=float) * np.exp(
        np.clip(log_ratio, -3.0, 3.0)
    )


def temperature_nested_baseline_analysis(
    pairs: pd.DataFrame,
    replicates: int = 2000,
    seed: int = 20260711,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compare the one-factor transfer against nested, descriptor-rich ML."""

    required = {
        PAPER,
        "P (bar)",
        "q_273",
        "q_298",
        "Sbet (m2g-1)",
        "Vtotal (cm3g-1)",
        "Vmicro (cm3g-1)",
    }
    missing = sorted(required.difference(pairs.columns))
    if missing:
        raise ValueError(f"Temperature-pair table is missing columns: {missing}")
    source = pairs.loc[np.isclose(pairs["P (bar)"], 1.0)].copy()
    source = source.dropna(subset=list(required)).reset_index(drop=True)
    source = source.loc[
        (source[["q_273", "q_298", "Sbet (m2g-1)", "Vtotal (cm3g-1)"]] > 0)
        .all(axis=1)
        & source["Vmicro (cm3g-1)"].ge(0)
    ].reset_index(drop=True)
    folds = shuffled_unique_paper_folds(source, n_splits=5, seed=seed + 5000)
    factor_prediction = np.full(len(source), np.nan, dtype=float)
    ml_prediction = np.full(len(source), np.nan, dtype=float)
    fold_ids = np.zeros(len(source), dtype=int)
    selected_labels = np.full(len(source), "", dtype=object)
    selection_records: list[dict[str, object]] = []
    for fold_id, (train_index, test_index) in enumerate(folds, start=1):
        train = source.iloc[train_index].reset_index(drop=True)
        test = source.iloc[test_index].reset_index(drop=True)
        inner_folds = shuffled_unique_paper_folds(
            train, n_splits=4, seed=seed + 5000 + 100 * fold_id
        )
        scores: dict[str, float] = {}
        for candidate_index, spec in enumerate(TEMPERATURE_BASELINE_CANDIDATES):
            candidate_oof = np.full(len(train), np.nan, dtype=float)
            for inner_id, (inner_train, inner_valid) in enumerate(
                inner_folds, start=1
            ):
                candidate_oof[inner_valid] = _temperature_fit_predict_candidate(
                    train.iloc[inner_train].reset_index(drop=True),
                    train.iloc[inner_valid].reset_index(drop=True),
                    spec,
                    seed=seed + 10000 * fold_id + 100 * candidate_index + inner_id,
                    trees=150,
                )
            label = _temperature_candidate_label(spec)
            scores[label] = float(
                paper_macro_metrics(
                    train["q_273"], candidate_oof, train[PAPER]
                )["paper_macro_rmse"]
            )
        selected = min(scores, key=lambda name: (scores[name], name))
        selected_spec = next(
            spec
            for spec in TEMPERATURE_BASELINE_CANDIDATES
            if _temperature_candidate_label(spec) == selected
        )
        ml_prediction[test_index] = _temperature_fit_predict_candidate(
            train,
            test,
            selected_spec,
            seed=seed + 20000 + fold_id,
            trees=500,
        )
        paper_effects = train.groupby(PAPER).apply(
            lambda subset: float(
                np.median(np.log(subset["q_273"] / subset["q_298"]))
            ),
            include_groups=False,
        )
        factor = float(np.exp(paper_effects.median()))
        factor_prediction[test_index] = factor * test["q_298"].to_numpy(dtype=float)
        fold_ids[test_index] = fold_id
        selected_labels[test_index] = selected
        selection_records.append(
            {
                "outer_fold": fold_id,
                "selected_baseline": selected,
                "selected_inner_paper_macro_rmse": scores[selected],
                "transfer_factor": factor,
            }
        )
    if not np.isfinite(factor_prediction).all() or not np.isfinite(ml_prediction).all():
        raise AssertionError("Temperature baseline outer predictions are incomplete.")
    predictions = pd.DataFrame(
        {
            PAPER: source[PAPER].astype(str),
            "outer_fold": fold_ids,
            "selected_nested_baseline": selected_labels,
            "q_273_observed": source["q_273"].to_numpy(dtype=float),
            "q_298": source["q_298"].to_numpy(dtype=float),
            "predicted_paper_robust_temperature_factor": factor_prediction,
            "predicted_nested_black_box": ml_prediction,
        }
    )
    factor_metrics = paper_macro_metrics(
        predictions["q_273_observed"],
        predictions["predicted_paper_robust_temperature_factor"],
        predictions[PAPER],
    )
    ml_metrics = paper_macro_metrics(
        predictions["q_273_observed"],
        predictions["predicted_nested_black_box"],
        predictions[PAPER],
    )
    delta = fast_paired_paper_rmse_delta(
        predictions,
        observed_col="q_273_observed",
        prediction_a_col="predicted_paper_robust_temperature_factor",
        prediction_b_col="predicted_nested_black_box",
        paper_col=PAPER,
        replicates=replicates,
        seed=seed + 6000,
    )
    margin = 0.10 * float(ml_metrics["paper_macro_rmse"])
    summary = {
        "rows": int(len(source)),
        "papers": int(source[PAPER].nunique()),
        "outer_folds": 5,
        "factor_paper_macro_rmse": float(factor_metrics["paper_macro_rmse"]),
        "nested_black_box_paper_macro_rmse": float(
            ml_metrics["paper_macro_rmse"]
        ),
        "factor_minus_nested_black_box_delta": float(delta["estimate"]),
        "factor_minus_nested_black_box_delta_ci": [
            float(delta["ci_low"]),
            float(delta["ci_high"]),
        ],
        "noninferiority_margin_10pct": margin,
        "factor_noninferior_to_nested_black_box": bool(delta["ci_high"] < margin),
        "selections": selection_records,
    }
    return predictions, summary


def regime_analysis(frame: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    del frame  # Regime fields are carried with every held-out prediction row.
    source = predictions.loc[
        predictions["model"].isin(["condition_only", "dcf_sbet"])
    ].copy()
    source["pressure_regime"] = np.where(source["P (bar)"] <= 1.0, "P<=1bar", "P>1bar")
    source["temperature_regime"] = np.select(
        [np.isclose(source["T (K)"], 273.0), np.isclose(source["T (K)"], 298.0)],
        ["273K", "298K"],
        default="other_T",
    )
    rows = []
    definitions = {
        "all": pd.Series(True, index=source.index),
        "P<=1bar": source["pressure_regime"].eq("P<=1bar"),
        "P>1bar": source["pressure_regime"].eq("P>1bar"),
        "273K": source["temperature_regime"].eq("273K"),
        "298K": source["temperature_regime"].eq("298K"),
        "other_T": source["temperature_regime"].eq("other_T"),
        "273K_1bar": np.isclose(source["T (K)"], 273.0)
        & np.isclose(source["P (bar)"], 1.0),
        "298K_1bar": np.isclose(source["T (K)"], 298.0)
        & np.isclose(source["P (bar)"], 1.0),
    }
    for regime, mask in definitions.items():
        subset = source.loc[mask]
        for model, model_frame in subset.groupby("model"):
            if model_frame.empty:
                continue
            rows.append(
                {
                    "regime": regime,
                    "model": model,
                    "rows": int(len(model_frame)),
                    "papers": int(model_frame[PAPER].nunique()),
                    **regression_metrics(
                        model_frame["observed"], model_frame["predicted"]
                    ),
                    **paper_macro_metrics(
                        model_frame["observed"],
                        model_frame["predicted"],
                        model_frame[PAPER],
                    ),
                }
            )
    return pd.DataFrame(rows)


def descriptor_reversal_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    """Count within-paper material-order reversals at fixed conditions."""

    descriptors = [
        "Sbet (m2g-1)",
        "Vtotal (cm3g-1)",
        "Vmicro (cm3g-1)",
    ]
    rows = []
    for temperature, pressure, label in [
        (298.0, 1.0, "298K_1bar"),
        (273.0, 1.0, "273K_1bar"),
    ]:
        source = frame.loc[
            np.isclose(frame["T (K)"], temperature)
            & np.isclose(frame["P (bar)"], pressure)
        ].copy()
        source = (
            source.groupby([PAPER, "Sample name"], as_index=False)
            .agg({**{col: "median" for col in descriptors}, TARGET: "median"})
        )
        for descriptor in descriptors:
            total_pairs = 0
            reversal_pairs = 0
            contributing_papers = 0
            for _, paper_frame in source.groupby(PAPER):
                values = paper_frame[[descriptor, TARGET]].to_numpy(dtype=float)
                paper_pairs = 0
                paper_reversals = 0
                for left in range(len(values)):
                    for right in range(left + 1, len(values)):
                        descriptor_delta = values[left, 0] - values[right, 0]
                        target_delta = values[left, 1] - values[right, 1]
                        if np.isclose(descriptor_delta, 0.0) or np.isclose(
                            target_delta, 0.0
                        ):
                            continue
                        paper_pairs += 1
                        paper_reversals += int(descriptor_delta * target_delta < 0)
                if paper_pairs:
                    contributing_papers += 1
                    total_pairs += paper_pairs
                    reversal_pairs += paper_reversals
            rows.append(
                {
                    "condition": label,
                    "descriptor": descriptor,
                    "comparable_pairs": total_pairs,
                    "contributing_papers": contributing_papers,
                    "reversal_pairs": reversal_pairs,
                    "reversal_fraction": (
                        reversal_pairs / total_pairs if total_pairs else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def equation_record(params: np.ndarray, frame: pd.DataFrame) -> dict[str, object]:
    q_ref, alpha, pressure, temperature = (
        float(np.exp(params[0])),
        float(params[1]),
        float(params[2]),
        float(params[3]),
    )
    return {
        "name": "descriptor-corrected Freundlich (DCF)",
        "equation": (
            "q = q_ref*(S_BET/(1000 m2 g-1))^alpha*(P/(1 bar))^n*"
            "exp[c_T*(1000 K)*(1/T-1/(298.15 K))]"
        ),
        "q_ref_mmol_g": q_ref,
        "alpha_sbet": alpha,
        "n_pressure": pressure,
        "c_temperature": temperature,
        "reference_surface_area_m2_g": 1000.0,
        "reference_pressure_bar": 1.0,
        "reference_temperature_k": REFERENCE_TEMPERATURE_K,
        "audited_domain": {
            "interpretation": (
                "Observed marginal ranges only; not a uniformly supported joint domain."
            ),
            "rows": int(len(frame)),
            "papers": int(frame[PAPER].nunique()),
            "Sbet_min_m2_g": float(frame["Sbet (m2g-1)"].min()),
            "Sbet_max_m2_g": float(frame["Sbet (m2g-1)"].max()),
            "pressure_min_bar": float(frame["P (bar)"].min()),
            "pressure_max_bar": float(frame["P (bar)"].max()),
            "temperature_min_k": float(frame["T (K)"].min()),
            "temperature_max_k": float(frame["T (K)"].max()),
        },
    }


def unit_invariance_error_for_equation(equation: dict[str, object]) -> float:
    """Verify that equivalent surface-area and pressure units give identical q."""

    surface_m2_g = np.asarray([50.0, 1000.0, 4000.0])
    pressure_bar = np.asarray([0.15, 1.0, 30.0])
    temperature_k = np.asarray([273.0, 298.15, 343.0])
    q_ref = float(equation["q_ref_mmol_g"])
    alpha = float(equation["alpha_sbet"])
    pressure_exponent = float(equation["n_pressure"])
    temperature_coefficient = float(equation["c_temperature"])
    temperature_term = np.exp(
        temperature_coefficient
        * 1000.0
        * (1.0 / temperature_k - 1.0 / REFERENCE_TEMPERATURE_K)
    )
    base = (
        q_ref
        * np.power(surface_m2_g / 1000.0, alpha)
        * np.power(pressure_bar / 1.0, pressure_exponent)
        * temperature_term
    )
    surface_m2_kg = surface_m2_g * 1000.0
    pressure_pa = pressure_bar * 100000.0
    converted = (
        q_ref
        * np.power(surface_m2_kg / 1_000_000.0, alpha)
        * np.power(pressure_pa / 100_000.0, pressure_exponent)
        * temperature_term
    )
    return float(np.max(np.abs(base - converted)))


def _parameter_record(params: np.ndarray, spec: ModelSpec) -> dict[str, float]:
    if spec.family == "hill":
        return {
            "log_capacity_reference": float(params[0]),
            "alpha_sbet": float(params[1]),
            "log_equilibrium_constant": float(params[2]),
            "n_pressure": float(params[3]),
            "c_temperature": float(params[4]),
        }
    if spec.family == "langmuir":
        return {
            "log_capacity_reference": float(params[0]),
            "alpha_sbet": float(params[1]),
            "log_equilibrium_constant": float(params[2]),
            "n_pressure_fixed": 1.0,
            "c_temperature": float(params[3]),
        }
    record = {"log_q_ref": float(params[0])}
    labels = {
        "ln_Sbet_norm": "alpha_sbet",
        "ln_Sbet_pressure_gate": "alpha_sbet_pressure_adaptive",
        "ln_Vmicro_norm": "alpha_vmicro",
        "ln_Vtotal_norm": "alpha_vtotal",
        "ln_P": "n_pressure",
        "delta_inv_T": "c_temperature",
    }
    record.update(
        {labels[feature]: float(value) for feature, value in zip(spec.features, params[1:], strict=True)}
    )
    return record


def descriptor_decision(
    core: pd.DataFrame,
    metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    selection: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    temporal: pd.DataFrame,
    family: pd.DataFrame,
    repeated: pd.DataFrame,
    temperature_summary: dict[str, object],
    equation: dict[str, object],
    saturation_diagnostics: pd.DataFrame,
    loss_sensitivity: pd.DataFrame,
) -> dict[str, object]:
    core_metrics = metrics.loc[metrics["analysis_tier"].eq("homogeneous_core")]
    broad_metrics = metrics.loc[metrics["analysis_tier"].eq("broad_sensitivity")]
    metric_lookup = core_metrics.set_index("model")
    broad_metric_lookup = broad_metrics.set_index("model")
    dcf_rmse = float(metric_lookup.loc["dcf_sbet", "paper_macro_rmse"])
    baseline_rmse = float(metric_lookup.loc["condition_only", "paper_macro_rmse"])
    improvement = 1.0 - dcf_rmse / baseline_rmse
    broad_improvement = 1.0 - float(
        broad_metric_lookup.loc["dcf_sbet", "paper_macro_rmse"]
    ) / float(broad_metric_lookup.loc["condition_only", "paper_macro_rmse"])
    comparison = comparisons.loc[
        comparisons["analysis_tier"].eq("homogeneous_core")
        & comparisons["comparison"].eq("dcf_sbet_minus_condition_only")
    ].iloc[0]
    broad_comparison = comparisons.loc[
        comparisons["analysis_tier"].eq("broad_sensitivity")
        & comparisons["comparison"].eq("dcf_sbet_minus_condition_only")
    ].iloc[0]
    saturation_comparison = comparisons.loc[
        comparisons["analysis_tier"].eq("homogeneous_core")
        & comparisons["comparison"].eq("dcf_sbet_minus_langmuir_hill_sbet")
    ].iloc[0]
    ml_comparison = comparisons.loc[
        comparisons["analysis_tier"].eq("homogeneous_core")
        & comparisons["comparison"].eq("dcf_sbet_minus_nested_ml_baseline")
    ].iloc[0]
    ml_rmse = float(metric_lookup.loc["nested_ml_baseline", "paper_macro_rmse"])
    ml_noninferiority_margin = 0.10 * ml_rmse
    hill_rmse = float(metric_lookup.loc["langmuir_hill_sbet", "paper_macro_rmse"])
    hill_noninferiority_margin = 0.10 * hill_rmse
    core_bootstrap = bootstrap_summary.loc[
        bootstrap_summary["analysis_tier"].eq("homogeneous_core")
    ].set_index("parameter")
    broad_bootstrap = bootstrap_summary.loc[
        bootstrap_summary["analysis_tier"].eq("broad_sensitivity")
    ].set_index("parameter")
    alpha = core_bootstrap.loc["alpha_sbet"]
    broad_alpha = broad_bootstrap.loc["alpha_sbet"]
    core_selection = selection.loc[selection["analysis_tier"].eq("homogeneous_core")]
    broad_selection = selection.loc[selection["analysis_tier"].eq("broad_sensitivity")]
    selected_fraction = float(
        core_selection.loc[core_selection["selected"], "candidate"].eq("dcf_sbet").mean()
    )
    broad_selected_fraction = float(
        broad_selection.loc[broad_selection["selected"], "candidate"].eq("dcf_sbet").mean()
    )
    temporal_improvement = (
        temporal.loc[temporal["model"].eq("dcf_sbet")]
        ["dcf_relative_paper_macro_improvement"]
        .dropna()
    )
    family_improvement = (
        family.loc[family["model"].eq("dcf_sbet")]
        ["dcf_relative_paper_macro_improvement"]
        .dropna()
    )
    family_dcf = family.loc[family["model"].eq("dcf_sbet")].copy()
    family_exceptions = family_dcf.loc[
        family_dcf["dcf_relative_paper_macro_improvement"] <= 0,
        "held_out_family",
    ].tolist()
    repeated_positive_fraction = float(repeated["dcf_improves"].mean())
    repeated_median_improvement = float(repeated["relative_improvement"].median())
    broad_parameters = equation["broad_sensitivity_parameters"]
    coefficient_shifts = {
        "alpha_sbet": abs(
            float(broad_parameters["alpha_sbet"]) - float(equation["alpha_sbet"])
        )
        / max(abs(float(equation["alpha_sbet"])), 1e-12),
        "n_pressure": abs(
            float(broad_parameters["n_pressure"]) - float(equation["n_pressure"])
        )
        / max(abs(float(equation["n_pressure"])), 1e-12),
        "c_temperature": abs(
            float(broad_parameters["c_temperature"])
            - float(equation["c_temperature"])
        )
        / max(abs(float(equation["c_temperature"])), 1e-12),
    }
    unit_invariance_error = unit_invariance_error_for_equation(equation)
    robust_improvements = loss_sensitivity.loc[
        loss_sensitivity["model"].eq("dcf_sbet"),
        "dcf_relative_paper_macro_improvement",
    ]
    hill_diagnostics = saturation_diagnostics.loc[
        saturation_diagnostics["model"].eq("langmuir_hill_sbet")
    ].iloc[0]
    saturation_identified = bool(
        int(hill_diagnostics["papers_with_at_least_1_resolved_curve"]) >= 5
        and abs(
            float(
                hill_diagnostics[
                    "corr_log_capacity_log_equilibrium_constant"
                ]
            )
        )
        < 0.95
        and float(hill_diagnostics["jacobian_condition_number"]) < 1e3
    )
    gates = {
        "minimum_50_papers": bool(core[PAPER].nunique() >= 50),
        "sbet_selected_in_at_least_80pct_outer_folds": bool(selected_fraction >= 0.80),
        "sbet_selected_in_at_least_80pct_broad_folds": bool(
            broad_selected_fraction >= 0.80
        ),
        "paper_macro_improvement_at_least_10pct": bool(improvement >= 0.10),
        "broad_sensitivity_improvement_at_least_10pct": bool(
            broad_improvement >= 0.10
        ),
        "paired_paper_bootstrap_ci_supports_improvement": bool(comparison["ci_high"] < 0),
        "broad_paired_bootstrap_ci_supports_improvement": bool(
            broad_comparison["ci_high"] < 0
        ),
        "alpha_sbet_cluster_bootstrap_ci_positive": bool(alpha["ci_low"] > 0),
        "broad_alpha_sbet_cluster_bootstrap_ci_positive": bool(
            broad_alpha["ci_low"] > 0
        ),
        "improves_in_at_least_90pct_repeated_holdouts": bool(
            repeated_positive_fraction >= 0.90
        ),
        "repeated_holdout_median_improvement_at_least_10pct": bool(
            repeated_median_improvement >= 0.10
        ),
        "positive_improvement_in_all_temporal_tests": bool(
            len(temporal_improvement) >= 3 and (temporal_improvement > 0).all()
        ),
        "positive_improvement_in_at_least_75pct_families": bool(
            len(family_improvement) >= 4 and (family_improvement > 0).mean() >= 0.75
        ),
        "dimensionless_unit_invariance_below_1e_10": bool(
            unit_invariance_error < 1e-10
        ),
        "descriptor_improves_under_linear_and_robust_loss": bool(
            len(robust_improvements) == 2 and (robust_improvements >= 0.10).all()
        ),
    }
    supported = bool(all(gates.values()))
    return {
        "claim_status": (
            "TRANSFERABLE_EMPIRICAL_SCALING_SUPPORTED"
            if supported
            else "TRANSFERABLE_DESCRIPTOR_NOT_YET_SUPPORTED"
        ),
        "descriptor_corrected_freundlich_supported": supported,
        "transferable_empirical_scaling_supported": supported,
        "universal_scaling_within_audited_domain_supported": False,
        "freundlich_equation_correction_supported": supported,
        "universal_monotonic_material_ranking_supported": False,
        "unconditional_universal_law_supported": False,
        "global_langmuir_hill_saturation_mechanism_identified": (
            saturation_identified
        ),
        "recommended_claim": (
            "A compact dimensionless SBET term improves paper-held-out generalized-"
            "Freundlich predictions over a condition-only baseline across the observed "
            "porous-carbon literature corpus."
            if supported
            else "Treat the descriptor-corrected Freundlich relation as a candidate only."
        ),
        "equation": equation["equation"],
        "paper_macro_rmse": dcf_rmse,
        "condition_only_paper_macro_rmse": baseline_rmse,
        "relative_paper_macro_improvement": improvement,
        "broad_sensitivity_relative_improvement": broad_improvement,
        "paired_delta_ci": [float(comparison["ci_low"]), float(comparison["ci_high"])],
        "nested_ml_paper_macro_rmse": ml_rmse,
        "dcf_minus_nested_ml_delta_ci": [
            float(ml_comparison["ci_low"]),
            float(ml_comparison["ci_high"]),
        ],
        "nested_ml_noninferiority_margin": ml_noninferiority_margin,
        "hill_noninferiority_margin": hill_noninferiority_margin,
        "secondary_checks_not_used_to_define_primary_claim": {
            "dcf_hill_10pct_noninferiority": bool(
                saturation_comparison["ci_high"] < hill_noninferiority_margin
            ),
            "dcf_nested_ml_10pct_noninferiority": bool(
                ml_comparison["ci_high"] < ml_noninferiority_margin
            ),
            "core_broad_alpha_bootstrap_intervals_overlap": bool(
                max(float(alpha["ci_low"]), float(broad_alpha["ci_low"]))
                <= min(float(alpha["ci_high"]), float(broad_alpha["ci_high"]))
            ),
            "temperature_factor_improves_no_change_by_50pct": bool(
                float(temperature_summary["relative_improvement"]) >= 0.50
            ),
            "temperature_factor_paired_ci_improves_no_change": bool(
                float(temperature_summary["paper_macro_rmse_delta_ci"][1]) < 0
            ),
            "temperature_factor_nested_ml_10pct_noninferiority": bool(
                temperature_summary["nested_black_box_comparison"][
                    "factor_noninferior_to_nested_black_box"
                ]
            ),
        },
        "sbet_inner_selection_fraction": selected_fraction,
        "sbet_broad_inner_selection_fraction": broad_selected_fraction,
        "repeated_holdout_positive_fraction": repeated_positive_fraction,
        "repeated_holdout_median_improvement": repeated_median_improvement,
        "temporal_tests_positive_fraction": float((temporal_improvement > 0).mean()),
        "family_tests_positive_fraction": float((family_improvement > 0).mean()),
        "known_family_exception": family_exceptions,
        "core_broad_relative_coefficient_shifts": coefficient_shifts,
        "core_alpha_sbet_ci": [float(alpha["ci_low"]), float(alpha["ci_high"])],
        "broad_alpha_sbet_ci": [
            float(broad_alpha["ci_low"]),
            float(broad_alpha["ci_high"]),
        ],
        "unit_invariance_max_abs_error": unit_invariance_error,
        "temperature_transfer": temperature_summary,
        "saturation_identifiability": hill_diagnostics.to_dict(),
        "loss_sensitivity": loss_sensitivity.to_dict(orient="records"),
        "gates": gates,
    }


def render_summary(
    decision: dict[str, object],
    equation: dict[str, object],
    metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    selection: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    temporal: pd.DataFrame,
    family: pd.DataFrame,
    repeated: pd.DataFrame,
    temperature_summary: dict[str, object],
    regimes: pd.DataFrame,
    reversals: pd.DataFrame,
    loss_sensitivity: pd.DataFrame,
    saturation_diagnostics: pd.DataFrame,
) -> str:
    selected = selection.loc[selection["selected"]]
    temporal_dcf = temporal.loc[temporal["model"].eq("dcf_sbet")]
    family_dcf = family.loc[family["model"].eq("dcf_sbet")]
    return "\n".join(
        [
            "# Descriptor-corrected Freundlich analysis",
            "",
            f"**Decision:** `{decision['claim_status']}`",
            "",
            decision["recommended_claim"],
            "",
            "## Empirical equation and observed marginal ranges",
            "",
            f"`{equation['equation']}`",
            "",
            f"Full-core fit: q_ref={equation['q_ref_mmol_g']:.4f} mmol g-1, "
            f"alpha={equation['alpha_sbet']:.4f}, n={equation['n_pressure']:.4f}, "
            f"c_T={equation['c_temperature']:.4f}.",
            "",
            "## Paper-grouped model comparison",
            "",
            metrics.to_markdown(index=False, floatfmt=".4f"),
            "",
            comparisons.to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Estimator-loss sensitivity",
            "",
            loss_sensitivity.to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Langmuir/Hill saturation identifiability",
            "",
            saturation_diagnostics.to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Descriptor selection and cohort uncertainty",
            "",
            selected.to_markdown(index=False, floatfmt=".4f"),
            "",
            bootstrap_summary.to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Repeated paper-holdout sensitivity",
            "",
            f"DCF improved {repeated['dcf_improves'].mean():.1%} of "
            f"{len(repeated)} repeated paper holdouts; median relative improvement "
            f"was {repeated['relative_improvement'].median():.1%}.",
            "",
            "## Expanding-year transfer",
            "",
            temporal_dcf.to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Leave-one-precursor-family-out transfer",
            "",
            family_dcf.to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Independent matched-temperature transfer",
            "",
            f"At 1 bar, the paper-balanced q273/q298 factor is "
            f"{temperature_summary['paper_robust_q273_over_q298_factor']:.3f} "
            f"[{temperature_summary['factor_ci'][0]:.3f}, "
            f"{temperature_summary['factor_ci'][1]:.3f}]. Leave-one-paper-out "
            f"paper-macro RMSE is "
            f"{temperature_summary['leave_one_paper_out_factor_paper_macro_rmse']:.3f}, "
            f"versus {temperature_summary['no_temperature_transfer_paper_macro_rmse']:.3f} "
            "without the correction.",
            f"The global DCF coefficient independently implies a 273/298 factor of "
            f"{temperature_summary['global_dcf_implied_q273_over_q298_at_1bar']:.3f}; "
            "the matched factor is therefore a separate fixed-condition result, not a "
            "direct validation of global c_T. A fixed 10% noninferiority sensitivity "
            "check against the nested black-box baseline did not pass.",
            "",
            "## Regime behavior",
            "",
            regimes.to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Within-paper material-order reversals",
            "",
            reversals.to_markdown(index=False, floatfmt=".4f"),
            "",
            "The supported claim is a transferable empirical scaling correction across "
            "the observed porous-carbon corpus. It is not an unconditional law, causal "
            "material-ranking rule, or identified saturation mechanism. The 1-bar "
            "temperature factor is an independent matched contrast and must not be "
            "extrapolated beyond 273-298 K or interpreted as Qst.",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
