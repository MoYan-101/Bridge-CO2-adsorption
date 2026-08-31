"""Guided BMS recovery of dimensionless DCF-like CO2 adsorption equations.

This runner is intentionally separate from ``run_all_bms.py``.  It addresses
an empirical scaling question on the frozen 906-record homogeneous core; it
does not search for, or relax the scientific gate on, a global saturation law.

BMS is used only to propose an affine support over predeclared dimensionless
basis variables.  Each proposed support is re-fitted with article-balanced,
physically bounded weighted least squares.  Formula selection occurs inside
article-disjoint inner folds, and the selected family is evaluated once on the
frozen outer test articles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ARCHIVE_ROOT = Path(__file__).resolve().parents[1]
MODULE_ROOT = Path(__file__).resolve().parent
if str(ARCHIVE_ROOT) not in sys.path:
    sys.path.insert(0, str(ARCHIVE_ROOT))
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))
if "MPLCONFIGDIR" not in os.environ:
    mpl_cache = Path(tempfile.gettempdir()) / "co2_guided_bms_matplotlib_cache"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_cache)
if "XDG_CACHE_HOME" not in os.environ:
    xdg_cache = Path(tempfile.gettempdir()) / "co2_guided_bms_xdg_cache"
    xdg_cache.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = str(xdg_cache)

import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import Bounds, LinearConstraint, lsq_linear, minimize

from bms_adapter import BMSAdapter, CandidateEquation
from evaluation_protocol import (
    paired_paper_error_delta,
    paper_balanced_weights,
    paper_macro_metrics,
    regression_metrics,
)
from regression_fitting.paired_chemistry_comparison import (
    ANALYSIS_TIER,
    DEFAULT_FOLD_REGISTRY,
    DEFAULT_SEED,
    DEFAULT_SOURCE,
    OUTER_FOLD,
    PAPER,
    RECORD,
    TARGET,
    attach_outer_folds,
    load_frozen_fold_registry,
    load_paired_cohorts,
)


REFERENCE_SBET_M2_G = 1000.0
REFERENCE_PRESSURE_BAR = 1.0
REFERENCE_TEMPERATURE_K = 298.15
REFERENCE_UPTAKE_MMOL_G = 1.0

X_S = "x_S"
X_P = "x_P"
X_T = "x_T"
X_SP = "x_SxP"
X_P2 = "x_P2"
X_S2 = "x_S2"
MAIN_BASIS = (X_S, X_P, X_T)
EXTENDED_BASIS = (X_S, X_P, X_T, X_SP, X_P2, X_S2)

DEFAULT_DECISION_FILE = (
    ARCHIVE_ROOT / "results/reference/white_box/scientific_decision.json"
)
DEFAULT_BMS_SOURCE = ARCHIVE_ROOT / "external" / "machine-scientist"
SUPPORTED_IMPORTS = ("pybms", "bms", "Bayesian_Machine_Scientist")
PARAMETER_PATTERN = re.compile(r"_a\d+_")


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    bms_seeds: tuple[int, ...]
    temperatures: tuple[float, ...]
    burnin: int
    samples: int
    thin: int
    max_candidates: int
    progress_every: int
    outer_folds: int | None
    inner_folds: int | None
    bootstrap_replicates: int
    claim_eligible: bool


@dataclass(frozen=True)
class SearchSpace:
    name: str
    basis: tuple[str, ...]
    num_parameters: int
    max_tree_size: int
    operators: dict[str, int]


@dataclass(frozen=True)
class FittedAffine:
    support: tuple[str, ...]
    intercept: float
    coefficients: dict[str, float]
    weighted_log_sse: float
    min_dlogq_dx_s: float
    min_dlogq_dx_p: float
    min_dlogq_dx_t: float

    def predict_log(self, frame: pd.DataFrame) -> np.ndarray:
        prediction = np.full(len(frame), self.intercept, dtype=float)
        for name, coefficient in self.coefficients.items():
            prediction += coefficient * frame[name].to_numpy(dtype=float)
        return prediction

    def predict_uptake(self, frame: pd.DataFrame) -> np.ndarray:
        return np.exp(np.clip(self.predict_log(frame), -20.0, 20.0))


RUNTIME_PROFILES = {
    "quick": RuntimeProfile(
        name="quick",
        bms_seeds=(7,),
        temperatures=(1.0, 1.08, 1.25),
        burnin=25,
        samples=25,
        thin=2,
        max_candidates=20,
        progress_every=10,
        outer_folds=1,
        inner_folds=2,
        bootstrap_replicates=200,
        claim_eligible=False,
    ),
    "screening": RuntimeProfile(
        name="screening",
        bms_seeds=(7, 42, 2026),
        temperatures=(1.0, 1.06, 1.15, 1.35, 1.7, 2.2),
        burnin=75,
        samples=75,
        thin=3,
        max_candidates=30,
        progress_every=25,
        outer_folds=None,
        inner_folds=None,
        bootstrap_replicates=2000,
        claim_eligible=False,
    ),
    "full": RuntimeProfile(
        name="full",
        bms_seeds=(7, 42, 2026),
        temperatures=tuple([1.0] + [1.04**index for index in range(1, 12)]),
        burnin=250,
        samples=250,
        thin=10,
        max_candidates=50,
        progress_every=50,
        outer_folds=None,
        inner_folds=None,
        bootstrap_replicates=2000,
        claim_eligible=True,
    ),
}

SEARCH_SPACES = {
    "strict": SearchSpace(
        name="strict",
        basis=MAIN_BASIS,
        num_parameters=3,
        max_tree_size=13,
        operators={"-": 1, "+": 2, "*": 2},
    ),
    "extended": SearchSpace(
        name="extended",
        basis=EXTENDED_BASIS,
        num_parameters=6,
        max_tree_size=17,
        operators={"-": 1, "+": 2, "*": 2},
    ),
}


def transform_dimensionless(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the fixed-reference variables used by the guided search."""

    required = {
        "Sbet (m2g-1)",
        "P (bar)",
        "T (K)",
        TARGET,
        PAPER,
        RECORD,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Guided DCF input is missing required columns: {missing}")

    out = frame.copy()
    numeric = ["Sbet (m2g-1)", "P (bar)", "T (K)", TARGET]
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="raise")
    nonpositive = {
        column: int(out[column].le(0).sum()) for column in numeric if out[column].le(0).any()
    }
    if nonpositive:
        raise ValueError(
            "Dimensionless log variables require strictly positive S_BET, P, T, and q; "
            f"nonpositive counts={nonpositive}."
        )

    out[X_S] = np.log(out["Sbet (m2g-1)"] / REFERENCE_SBET_M2_G)
    out[X_P] = np.log(out["P (bar)"] / REFERENCE_PRESSURE_BAR)
    out[X_T] = 1000.0 * (
        1.0 / out["T (K)"] - 1.0 / REFERENCE_TEMPERATURE_K
    )
    out[X_SP] = out[X_S] * out[X_P]
    out[X_P2] = out[X_P] ** 2
    out[X_S2] = out[X_S] ** 2
    out["y_log"] = np.log(out[TARGET] / REFERENCE_UPTAKE_MMOL_G)
    if not np.isfinite(out[[*EXTENDED_BASIS, "y_log"]].to_numpy(dtype=float)).all():
        raise ValueError("Dimensionless transform produced non-finite values.")
    return out


def build_inner_fold_registry(
    frame: pd.DataFrame,
    *,
    seed: int,
    inner_folds: int,
) -> pd.DataFrame:
    """Assign each outer-training article to one exhaustive inner validation fold."""

    if inner_folds < 2:
        raise ValueError("inner_folds must be at least 2.")
    rows: list[dict[str, object]] = []
    all_papers = set(frame[PAPER].astype(str))
    for outer_fold in sorted(frame[OUTER_FOLD].astype(int).unique()):
        outer_test_papers = set(
            frame.loc[frame[OUTER_FOLD].eq(outer_fold), PAPER].astype(str)
        )
        train_papers = np.asarray(sorted(all_papers - outer_test_papers), dtype=object)
        if len(train_papers) < inner_folds:
            raise ValueError(
                f"Outer fold {outer_fold} has too few training papers for {inner_folds} inner folds."
            )
        rng = np.random.default_rng(seed + 100 * int(outer_fold))
        rng.shuffle(train_papers)
        for inner_fold, validation_papers in enumerate(
            np.array_split(train_papers, inner_folds), start=1
        ):
            for paper in sorted(str(value) for value in validation_papers):
                rows.append(
                    {
                        OUTER_FOLD: int(outer_fold),
                        "inner_fold": int(inner_fold),
                        PAPER: paper,
                        "role": "inner_validation",
                    }
                )
    registry = pd.DataFrame(rows)
    _validate_inner_registry(frame, registry, inner_folds=inner_folds)
    return registry.sort_values([OUTER_FOLD, "inner_fold", PAPER]).reset_index(drop=True)


def _validate_inner_registry(
    frame: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    inner_folds: int,
) -> None:
    all_papers = set(frame[PAPER].astype(str))
    for outer_fold in sorted(frame[OUTER_FOLD].astype(int).unique()):
        outer_test = set(frame.loc[frame[OUTER_FOLD].eq(outer_fold), PAPER].astype(str))
        subset = registry.loc[registry[OUTER_FOLD].eq(outer_fold)]
        if subset[PAPER].duplicated().any():
            raise AssertionError(f"Inner registry duplicates papers in outer fold {outer_fold}.")
        if set(subset[PAPER]).intersection(outer_test):
            raise AssertionError(f"Outer-test paper leaked into inner folds for outer fold {outer_fold}.")
        if set(subset[PAPER]) != all_papers - outer_test:
            raise AssertionError(f"Inner registry does not cover outer-training papers for fold {outer_fold}.")
        observed = sorted(subset["inner_fold"].astype(int).unique())
        if observed != list(range(1, inner_folds + 1)):
            raise AssertionError(
                f"Outer fold {outer_fold} expected inner folds 1..{inner_folds}, got {observed}."
            )


def article_balanced_resample(frame: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    """Give every search-training article the same row count for the BMS proposal step."""

    if frame.empty:
        raise ValueError("Cannot resample an empty search-training frame.")
    groups = sorted(frame[PAPER].astype(str).unique())
    rows_per_article = max(1, int(math.ceil(len(frame) / len(groups))))
    rng = np.random.default_rng(seed)
    sampled: list[pd.DataFrame] = []
    for paper in groups:
        subset = frame.loc[frame[PAPER].astype(str).eq(paper)]
        positions = rng.choice(
            len(subset),
            size=rows_per_article,
            replace=len(subset) < rows_per_article,
        )
        sampled.append(subset.iloc[positions].copy())
    result = pd.concat(sampled, ignore_index=True)
    return result.iloc[rng.permutation(len(result))].reset_index(drop=True)


def extract_affine_support(
    candidate: CandidateEquation,
    basis: Sequence[str],
) -> tuple[tuple[str, ...] | None, str]:
    """Accept only expressions affine in the supplied basis variables."""

    template = str(candidate.metadata.get("expression_template") or candidate.raw_expression)
    safe_names = [f"x{index}" for index in range(len(basis))]
    safe_symbols = {name: sp.Symbol(name) for name in safe_names}
    parameter_names = sorted(set(PARAMETER_PATTERN.findall(template)))
    locals_map: dict[str, sp.Symbol] = {
        **safe_symbols,
        **{name: sp.Symbol(name) for name in parameter_names},
    }
    try:
        expression = sp.expand(sp.sympify(template.replace("^", "**"), locals=locals_map))
    except Exception as exc:
        return None, f"parse_error:{exc}"
    unknown = expression.free_symbols.difference(set(locals_map.values()))
    if unknown:
        return None, "unknown_symbols:" + ",".join(sorted(str(value) for value in unknown))
    try:
        polynomial = sp.Poly(expression, *[safe_symbols[name] for name in safe_names])
    except sp.PolynomialError as exc:
        return None, f"non_polynomial:{exc}"
    if any(sum(monomial) > 1 for monomial in polynomial.monoms()):
        return None, "non_affine_in_predeclared_basis"
    support_safe: set[str] = set()
    for monomial, coefficient in polynomial.terms():
        if sp.simplify(coefficient) == 0:
            continue
        for index, degree in enumerate(monomial):
            if degree:
                support_safe.add(safe_names[index])
    support = tuple(name for safe, name in zip(safe_names, basis, strict=True) if safe in support_safe)
    return support, "accepted"


def family_name(support: Sequence[str]) -> str:
    return "intercept_only" if not support else "+".join(support)


def fit_affine_support(frame: pd.DataFrame, support: Sequence[str]) -> FittedAffine:
    """Refit one discovered support using article-balanced bounded log-WLS."""

    ordered_support = tuple(name for name in EXTENDED_BASIS if name in set(support))
    unknown = sorted(set(support).difference(EXTENDED_BASIS))
    if unknown:
        raise ValueError(f"Unknown affine basis terms: {unknown}")
    y = frame["y_log"].to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(frame), dtype=float)]
        + [frame[name].to_numpy(dtype=float) for name in ordered_support]
    )
    weights = paper_balanced_weights(frame[PAPER])
    sqrt_weights = np.sqrt(weights)

    lower = [-10.0]
    upper = [10.0]
    starts = [float(np.clip(np.average(y, weights=weights), -10.0, 10.0))]
    for name in ordered_support:
        if name == X_S:
            lower.append(0.0)
            upper.append(1.0)
            starts.append(0.25)
        elif name == X_P:
            lower.append(0.01)
            upper.append(2.0)
            starts.append(0.5)
        elif name == X_T:
            lower.append(0.0)
            upper.append(5.0)
            starts.append(1.0)
        else:
            lower.append(-5.0)
            upper.append(5.0)
            starts.append(0.0)
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)

    weighted_design = design * sqrt_weights[:, None]
    weighted_target = y * sqrt_weights
    initial_fit = lsq_linear(
        weighted_design,
        weighted_target,
        bounds=(lower_array, upper_array),
        method="trf",
        max_iter=5000,
    )
    if not initial_fit.success or not np.isfinite(initial_fit.x).all():
        initial = np.asarray(starts, dtype=float)
    else:
        initial = initial_fit.x

    derivative_matrix = _derivative_constraint_matrix(frame, ordered_support)
    if derivative_matrix.size and np.min(derivative_matrix @ initial) < -1e-9:
        initial = np.asarray(starts, dtype=float)

    def objective(params: np.ndarray) -> float:
        residual = design @ params - y
        return float(np.sum(weights * residual**2))

    def jacobian(params: np.ndarray) -> np.ndarray:
        residual = design @ params - y
        return 2.0 * design.T @ (weights * residual)

    constraints: list[LinearConstraint] = []
    if derivative_matrix.size:
        constraints.append(
            LinearConstraint(
                derivative_matrix,
                lb=np.zeros(derivative_matrix.shape[0]),
                ub=np.full(derivative_matrix.shape[0], np.inf),
            )
        )
    result = minimize(
        objective,
        x0=initial,
        jac=jacobian,
        method="SLSQP",
        bounds=Bounds(lower_array, upper_array),
        constraints=constraints,
        options={"maxiter": 5000, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Article-balanced affine refit failed: {result.message}")
    if derivative_matrix.size and np.min(derivative_matrix @ result.x) < -1e-7:
        raise RuntimeError("Affine refit violated the predeclared monotonic-response constraints.")

    coefficients = {
        name: float(value)
        for name, value in zip(ordered_support, result.x[1:], strict=True)
    }
    derivative_minima = _physical_derivative_minima(frame, coefficients)
    return FittedAffine(
        support=ordered_support,
        intercept=float(result.x[0]),
        coefficients=coefficients,
        weighted_log_sse=float(objective(result.x)),
        min_dlogq_dx_s=derivative_minima[X_S],
        min_dlogq_dx_p=derivative_minima[X_P],
        min_dlogq_dx_t=derivative_minima[X_T],
    )


def _derivative_constraint_matrix(
    frame: pd.DataFrame,
    support: Sequence[str],
) -> np.ndarray:
    """Constrain positive responses over the training-domain rectangle only."""

    n_parameters = 1 + len(support)
    if not support:
        return np.zeros((0, n_parameters), dtype=float)
    x_s_values = [float(frame[X_S].min()), float(frame[X_S].max())]
    x_p_values = [float(frame[X_P].min()), float(frame[X_P].max())]
    rows: list[np.ndarray] = []
    for x_s in x_s_values:
        for x_p in x_p_values:
            row_s = np.zeros(n_parameters, dtype=float)
            row_p = np.zeros(n_parameters, dtype=float)
            for index, name in enumerate(support, start=1):
                if name == X_S:
                    row_s[index] = 1.0
                elif name == X_P:
                    row_p[index] = 1.0
                elif name == X_SP:
                    row_s[index] = x_p
                    row_p[index] = x_s
                elif name == X_P2:
                    row_p[index] = 2.0 * x_p
                elif name == X_S2:
                    row_s[index] = 2.0 * x_s
            rows.extend([row_s, row_p])
    row_t = np.zeros(n_parameters, dtype=float)
    if X_T in support:
        row_t[1 + list(support).index(X_T)] = 1.0
    rows.append(row_t)
    return np.vstack(rows)


def _physical_derivative_minima(
    frame: pd.DataFrame,
    coefficients: dict[str, float],
) -> dict[str, float]:
    beta_s = coefficients.get(X_S, 0.0)
    beta_p = coefficients.get(X_P, 0.0)
    beta_t = coefficients.get(X_T, 0.0)
    beta_sp = coefficients.get(X_SP, 0.0)
    beta_p2 = coefficients.get(X_P2, 0.0)
    beta_s2 = coefficients.get(X_S2, 0.0)
    d_s = beta_s + beta_sp * frame[X_P].to_numpy(dtype=float) + 2.0 * beta_s2 * frame[X_S].to_numpy(dtype=float)
    d_p = beta_p + beta_sp * frame[X_S].to_numpy(dtype=float) + 2.0 * beta_p2 * frame[X_P].to_numpy(dtype=float)
    return {
        X_S: float(np.min(d_s)),
        X_P: float(np.min(d_p)),
        X_T: float(beta_t),
    }


def select_family_with_tolerance(
    family_scores: pd.DataFrame,
    *,
    tolerance_ratio: float,
) -> str:
    """Choose the simplest family within a predeclared RMSE tolerance."""

    if family_scores.empty:
        raise ValueError("No admissible BMS family was available for inner selection.")
    best = float(family_scores["inner_article_macro_rmse"].min())
    threshold = best * (1.0 + tolerance_ratio) if best > 0 else best + 1e-12
    eligible = family_scores.loc[
        family_scores["inner_article_macro_rmse"].le(threshold + 1e-12)
    ].copy()
    eligible = eligible.sort_values(
        [
            "support_size",
            "inner_article_macro_rmse",
            "representative_complexity",
            "representative_description_length",
            "family",
        ],
        kind="stable",
    )
    return str(eligible.iloc[0]["family"])


def choose_outer_family(local_winners: pd.DataFrame) -> tuple[str, list[str]]:
    """Choose an outer family by inner-winner recurrence, never outer-test error."""

    if local_winners.empty:
        raise ValueError("No inner local winners were available.")
    summary = (
        local_winners.groupby("family", sort=False)
        .agg(
            winner_count=("family", "size"),
            mean_inner_article_macro_rmse=("inner_article_macro_rmse", "mean"),
            support_size=("support_size", "min"),
            representative_complexity=("representative_complexity", "min"),
        )
        .reset_index()
        .sort_values(
            [
                "winner_count",
                "mean_inner_article_macro_rmse",
                "support_size",
                "representative_complexity",
                "family",
            ],
            ascending=[False, True, True, True, True],
            kind="stable",
        )
    )
    ranked = summary["family"].astype(str).tolist()
    return ranked[0], ranked


def _candidate_quality_key(candidate: CandidateEquation) -> tuple[float, float, float, str]:
    description_length = candidate.metadata.get("description_length")
    return (
        float(description_length) if description_length is not None else float("inf"),
        float(candidate.complexity) if candidate.complexity is not None else float("inf"),
        float(candidate.bic) if candidate.bic is not None else float("inf"),
        str(candidate.raw_expression),
    )


def _build_adapter(
    space: SearchSpace,
    profile: RuntimeProfile,
    bms_source: Path,
) -> BMSAdapter:
    return BMSAdapter(
        import_candidates=SUPPORTED_IMPORTS,
        source_dir=bms_source,
        max_candidates_per_run=profile.max_candidates,
        backend_options={
            "num_parameters": space.num_parameters,
            "temperatures": list(profile.temperatures),
            "max_tree_size": space.max_tree_size,
            "burnin": profile.burnin,
            "samples": profile.samples,
            "thin": profile.thin,
            "p_rr": 0.05,
            "p_long": 0.45,
            "progress_every": profile.progress_every,
            "operators": space.operators,
        },
    )


def _resolve_prior(space: SearchSpace, bms_source: Path) -> Path:
    prior_dir = bms_source / "Prior"
    pattern = (
        f"final_prior_param_sq.named_equations.nv{len(space.basis)}."
        f"np{space.num_parameters}*.dat"
    )
    matches = sorted(prior_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No BMS prior matches nv={len(space.basis)}, np={space.num_parameters} under {prior_dir}."
        )
    return matches[-1]


def _progress_callback(
    *,
    quiet: bool,
    space: str,
    outer_fold: int,
    inner_fold: int,
):
    if quiet:
        return None

    def callback(event: dict[str, Any]) -> None:
        phase = str(event.get("phase"))
        if phase not in {"burnin_start", "post_burnin_start", "completed"}:
            return
        print(
            "[guided-BMS] "
            f"space={space} outer={outer_fold} inner={inner_fold} "
            f"seed={event.get('seed')} phase={phase} "
            f"best_DL={event.get('best_description_length', 'N/A')}",
            flush=True,
        )

    return callback


def _discover_local_library(
    search_train: pd.DataFrame,
    *,
    space: SearchSpace,
    profile: RuntimeProfile,
    adapter: BMSAdapter,
    outer_fold: int,
    inner_fold: int,
    bms_seeds: Sequence[int],
    quiet: bool,
) -> tuple[dict[str, tuple[tuple[str, ...], CandidateEquation]], list[dict[str, object]]]:
    best_by_family: dict[str, tuple[tuple[str, ...], CandidateEquation]] = {}
    catalog: list[dict[str, object]] = []
    for bms_seed in bms_seeds:
        resample_seed = (
            int(bms_seed)
            + 100_000 * int(outer_fold)
            + 1_000 * int(inner_fold)
            + (0 if space.name == "strict" else 10_000_000)
        )
        balanced = article_balanced_resample(search_train, seed=resample_seed)
        X_search = balanced.loc[:, space.basis].copy()
        y_search = balanced["y_log"].copy()
        X_search = X_search - X_search.mean(axis=0)
        y_search = y_search - float(y_search.mean())
        candidates, _, search_run = adapter.run_search(
            X_train=X_search,
            y_train=y_search,
            feature_names=list(space.basis),
            seed=int(bms_seed),
            max_candidates=profile.max_candidates,
            progress_callback=_progress_callback(
                quiet=quiet,
                space=space.name,
                outer_fold=outer_fold,
                inner_fold=inner_fold,
            ),
        )
        for candidate in candidates:
            support, reason = extract_affine_support(candidate, space.basis)
            family = family_name(support or ()) if support is not None else ""
            catalog.append(
                {
                    "search_space": space.name,
                    OUTER_FOLD: outer_fold,
                    "inner_fold": inner_fold,
                    "bms_seed": int(bms_seed),
                    "backend": candidate.backend_name,
                    "raw_expression": candidate.raw_expression,
                    "expression_template": candidate.metadata.get("expression_template"),
                    "canonical_expression": candidate.metadata.get("canonical_expression"),
                    "description_length": candidate.metadata.get("description_length"),
                    "complexity": candidate.complexity,
                    "bic": candidate.bic,
                    "support": json.dumps(list(support or ())),
                    "family": family,
                    "affine_admissible": support is not None,
                    "admissibility_reason": reason,
                    "search_unique_formulas": search_run.unique_formulas_seen,
                    "selection_origin": candidate.metadata.get("selection_origin"),
                }
            )
            if support is None:
                continue
            current = best_by_family.get(family)
            if current is None or _candidate_quality_key(candidate) < _candidate_quality_key(current[1]):
                best_by_family[family] = (support, candidate)
    return best_by_family, catalog


def _score_local_families(
    search_train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    library: dict[str, tuple[tuple[str, ...], CandidateEquation]],
    search_space: str,
    outer_fold: int,
    inner_fold: int,
    tolerance_ratio: float,
) -> tuple[pd.DataFrame, dict[str, FittedAffine]]:
    rows: list[dict[str, object]] = []
    fits: dict[str, FittedAffine] = {}
    for family, (support, candidate) in sorted(library.items()):
        try:
            fitted = fit_affine_support(search_train, support)
            predicted = fitted.predict_uptake(validation)
            macro = paper_macro_metrics(validation[TARGET], predicted, validation[PAPER])
            row_metrics = regression_metrics(validation[TARGET], predicted)
        except Exception as exc:
            rows.append(
                {
                    "search_space": search_space,
                    OUTER_FOLD: outer_fold,
                    "inner_fold": inner_fold,
                    "family": family,
                    "support": json.dumps(list(support)),
                    "support_size": len(support),
                    "fit_success": False,
                    "fit_error": str(exc),
                    "inner_article_macro_rmse": np.nan,
                    "inner_row_rmse": np.nan,
                    "representative_complexity": candidate.complexity,
                    "representative_description_length": candidate.metadata.get("description_length"),
                    "selected_local_winner": False,
                }
            )
            continue
        fits[family] = fitted
        rows.append(
            {
                "search_space": search_space,
                OUTER_FOLD: outer_fold,
                "inner_fold": inner_fold,
                "family": family,
                "support": json.dumps(list(support)),
                "support_size": len(support),
                "fit_success": True,
                "fit_error": "",
                "inner_article_macro_rmse": macro["paper_macro_rmse"],
                "inner_article_macro_mae": macro["paper_macro_mae"],
                "inner_row_rmse": row_metrics["rmse"],
                "representative_complexity": candidate.complexity,
                "representative_description_length": candidate.metadata.get("description_length"),
                "selected_local_winner": False,
            }
        )
    scores = pd.DataFrame(rows)
    valid = scores.loc[scores["fit_success"].eq(True)].copy()  # noqa: E712
    winner = select_family_with_tolerance(valid, tolerance_ratio=tolerance_ratio)
    scores.loc[scores["family"].eq(winner), "selected_local_winner"] = True
    return scores, fits


def _equation_row(
    *,
    model: str,
    search_space: str,
    outer_fold: int | str,
    fitted: FittedAffine,
    selection: dict[str, object] | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "model": model,
        "search_space": search_space,
        OUTER_FOLD: outer_fold,
        "family": family_name(fitted.support),
        "support": json.dumps(list(fitted.support)),
        "intercept_ln_q_ref": fitted.intercept,
        "q_ref_mmol_g": float(np.exp(fitted.intercept)),
        "weighted_log_sse": fitted.weighted_log_sse,
        "min_dlogq_dx_s_train": fitted.min_dlogq_dx_s,
        "min_dlogq_dx_p_train": fitted.min_dlogq_dx_p,
        "min_dlogq_dx_t_train": fitted.min_dlogq_dx_t,
        "formula_log": _format_log_equation(fitted),
    }
    for basis in EXTENDED_BASIS:
        row[f"coef_{basis}"] = fitted.coefficients.get(basis, 0.0)
    row["C_T_K"] = 1000.0 * fitted.coefficients.get(X_T, 0.0)
    if selection:
        row.update(selection)
    return row


def _format_log_equation(fitted: FittedAffine) -> str:
    terms = [f"{fitted.intercept:.12g}"]
    for name in fitted.support:
        terms.append(f"({fitted.coefficients[name]:.12g})*{name}")
    return "ln(q/[1 mmol g^-1]) = " + " + ".join(terms)


def _prediction_rows(
    test: pd.DataFrame,
    predicted: np.ndarray,
    *,
    model: str,
    search_space: str,
    outer_fold: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for position, ((_, record), value) in enumerate(
        zip(test.iterrows(), predicted, strict=True)
    ):
        rows.append(
            {
                "model": model,
                "search_space": search_space,
                OUTER_FOLD: outer_fold,
                "record_index": int(record["record_index"]),
                RECORD: record[RECORD],
                PAPER: str(record[PAPER]),
                "row_number_within_outer_test": position,
                "observed": float(record[TARGET]),
                "predicted": float(value),
                "Sbet (m2g-1)": float(record["Sbet (m2g-1)"]),
                "P (bar)": float(record["P (bar)"]),
                "T (K)": float(record["T (K)"]),
            }
        )
    return rows


def run_search_space(
    frame: pd.DataFrame,
    inner_registry: pd.DataFrame,
    *,
    space: SearchSpace,
    profile: RuntimeProfile,
    analyzed_outer_folds: Sequence[int],
    analyzed_inner_folds: int,
    bms_seeds: Sequence[int],
    bms_source: Path,
    tolerance_ratio: float,
    quiet: bool,
) -> dict[str, list[dict[str, object]]]:
    adapter = _build_adapter(space, profile, bms_source)
    candidate_catalog: list[dict[str, object]] = []
    family_scores_rows: list[dict[str, object]] = []
    local_winner_rows: list[dict[str, object]] = []
    equation_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    for outer_fold in analyzed_outer_folds:
        outer_train = frame.loc[frame[OUTER_FOLD].ne(outer_fold)].reset_index(drop=True)
        outer_test = frame.loc[frame[OUTER_FOLD].eq(outer_fold)].reset_index(drop=True)
        if set(outer_train[PAPER]).intersection(outer_test[PAPER]):
            raise AssertionError(f"Article leakage in outer fold {outer_fold}.")
        fold_winners: list[dict[str, object]] = []
        support_lookup: dict[str, tuple[str, ...]] = {}

        for inner_fold in range(1, analyzed_inner_folds + 1):
            validation_papers = set(
                inner_registry.loc[
                    inner_registry[OUTER_FOLD].eq(outer_fold)
                    & inner_registry["inner_fold"].eq(inner_fold),
                    PAPER,
                ].astype(str)
            )
            search_train = outer_train.loc[
                ~outer_train[PAPER].astype(str).isin(validation_papers)
            ].reset_index(drop=True)
            validation = outer_train.loc[
                outer_train[PAPER].astype(str).isin(validation_papers)
            ].reset_index(drop=True)
            if not validation_papers or search_train.empty or validation.empty:
                raise AssertionError(
                    f"Invalid inner partition outer={outer_fold}, inner={inner_fold}."
                )
            if set(search_train[PAPER]).intersection(validation[PAPER]):
                raise AssertionError(
                    f"Article leakage in outer={outer_fold}, inner={inner_fold}."
                )

            library, catalog = _discover_local_library(
                search_train,
                space=space,
                profile=profile,
                adapter=adapter,
                outer_fold=outer_fold,
                inner_fold=inner_fold,
                bms_seeds=bms_seeds,
                quiet=quiet,
            )
            candidate_catalog.extend(catalog)
            scores, _ = _score_local_families(
                search_train,
                validation,
                library=library,
                search_space=space.name,
                outer_fold=outer_fold,
                inner_fold=inner_fold,
                tolerance_ratio=tolerance_ratio,
            )
            family_scores_rows.extend(scores.to_dict(orient="records"))
            winner = scores.loc[scores["selected_local_winner"].eq(True)].iloc[0]  # noqa: E712
            winner_record = winner.to_dict()
            fold_winners.append(winner_record)
            local_winner_rows.append(winner_record)
            support_lookup[str(winner["family"])] = tuple(json.loads(str(winner["support"])))

        winners = pd.DataFrame(fold_winners)
        selected_family, ranked_families = choose_outer_family(winners)
        selected_support = support_lookup[selected_family]
        fitted = fit_affine_support(outer_train, selected_support)
        predicted = fitted.predict_uptake(outer_test)
        selected_rows = winners.loc[winners["family"].eq(selected_family)]
        selection = {
            "inner_winner_count": int(len(selected_rows)),
            "inner_fold_count": int(analyzed_inner_folds),
            "mean_winner_inner_article_macro_rmse": float(
                selected_rows["inner_article_macro_rmse"].mean()
            ),
            "outer_family_rank_order": json.dumps(ranked_families),
            "selection_used_outer_test_error": False,
        }
        model = f"bms_{space.name}"
        equation_rows.append(
            _equation_row(
                model=model,
                search_space=space.name,
                outer_fold=outer_fold,
                fitted=fitted,
                selection=selection,
            )
        )
        prediction_rows.extend(
            _prediction_rows(
                outer_test,
                predicted,
                model=model,
                search_space=space.name,
                outer_fold=outer_fold,
            )
        )
        if not quiet:
            macro = paper_macro_metrics(outer_test[TARGET], predicted, outer_test[PAPER])
            print(
                f"[guided-BMS] completed space={space.name} outer={outer_fold} "
                f"family={selected_family} outer article-macro RMSE={macro['paper_macro_rmse']:.6f}",
                flush=True,
            )

    return {
        "candidate_catalog": candidate_catalog,
        "inner_family_scores": family_scores_rows,
        "inner_local_winners": local_winner_rows,
        "outer_equations": equation_rows,
        "predictions": prediction_rows,
    }


def run_anchor_models(
    frame: pd.DataFrame,
    *,
    analyzed_outer_folds: Sequence[int],
) -> dict[str, list[dict[str, object]]]:
    equations: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    anchors = {
        "condition_only_anchor": (X_P, X_T),
        "dcf_anchor": (X_S, X_P, X_T),
    }
    for outer_fold in analyzed_outer_folds:
        train = frame.loc[frame[OUTER_FOLD].ne(outer_fold)].reset_index(drop=True)
        test = frame.loc[frame[OUTER_FOLD].eq(outer_fold)].reset_index(drop=True)
        for model, support in anchors.items():
            fitted = fit_affine_support(train, support)
            equations.append(
                _equation_row(
                    model=model,
                    search_space="predeclared_anchor",
                    outer_fold=outer_fold,
                    fitted=fitted,
                    selection={
                        "selection_used_outer_test_error": False,
                        "eligible_as_bms_discovery": False,
                    },
                )
            )
            predictions.extend(
                _prediction_rows(
                    test,
                    fitted.predict_uptake(test),
                    model=model,
                    search_space="predeclared_anchor",
                    outer_fold=outer_fold,
                )
            )
    return {"outer_equations": equations, "predictions": predictions}


def summarize_predictions(
    predictions: pd.DataFrame,
    *,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    metric_rows: list[dict[str, object]] = []
    for model, subset in predictions.groupby("model", sort=True):
        row = {"model": model, "records": len(subset), "articles": subset[PAPER].nunique()}
        row.update(regression_metrics(subset["observed"], subset["predicted"]))
        row.update(paper_macro_metrics(subset["observed"], subset["predicted"], subset[PAPER]))
        metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows).sort_values("model").reset_index(drop=True)

    key_cols = [RECORD, PAPER, OUTER_FOLD, "observed"]
    wide = predictions.pivot(index=key_cols, columns="model", values="predicted").reset_index()
    comparisons: list[dict[str, object]] = []
    bms_models = sorted(name for name in predictions["model"].unique() if name.startswith("bms_"))
    for candidate in bms_models:
        for comparator in ("condition_only_anchor", "dcf_anchor"):
            if comparator not in wide.columns:
                continue
            result = paired_paper_error_delta(
                wide.dropna(subset=[candidate, comparator]),
                observed_col="observed",
                prediction_a_col=candidate,
                prediction_b_col=comparator,
                paper_col=PAPER,
                replicates=bootstrap_replicates,
                seed=seed,
            )
            comparisons.append(
                {
                    "comparison": f"{candidate}_minus_{comparator}",
                    "candidate": candidate,
                    "comparator": comparator,
                    "article_macro_rmse_delta_mmol_g": result["estimate"],
                    "article_cluster_95ci_low_mmol_g": result["ci_low"],
                    "article_cluster_95ci_high_mmol_g": result["ci_high"],
                }
            )
    if {"bms_strict", "bms_extended"}.issubset(wide.columns):
        result = paired_paper_error_delta(
            wide.dropna(subset=["bms_extended", "bms_strict"]),
            observed_col="observed",
            prediction_a_col="bms_extended",
            prediction_b_col="bms_strict",
            paper_col=PAPER,
            replicates=bootstrap_replicates,
            seed=seed + 1,
        )
        comparisons.append(
            {
                "comparison": "bms_extended_minus_bms_strict",
                "candidate": "bms_extended",
                "comparator": "bms_strict",
                "article_macro_rmse_delta_mmol_g": result["estimate"],
                "article_cluster_95ci_low_mmol_g": result["ci_low"],
                "article_cluster_95ci_high_mmol_g": result["ci_high"],
            }
        )
    comparison_frame = pd.DataFrame(comparisons)
    payload = {
        "primary_estimand": "concatenated outer-OOF article-macro RMSE in mmol g^-1",
        "metrics": metrics.to_dict(orient="records"),
        "paired_article_bootstrap_comparisons": comparison_frame.to_dict(orient="records"),
        "bootstrap_replicates": int(bootstrap_replicates),
        "bootstrap_seed": int(seed),
    }
    return metrics, comparison_frame, payload


def build_recurrence(
    outer_equations: pd.DataFrame,
    *,
    analyzed_outer_folds: Sequence[int],
) -> tuple[pd.DataFrame, dict[str, object]]:
    rows: list[dict[str, object]] = []
    decisions: dict[str, object] = {}
    denominator = len(analyzed_outer_folds)
    bms_equations = outer_equations.loc[outer_equations["model"].str.startswith("bms_")]
    for model, subset in bms_equations.groupby("model", sort=True):
        counts = Counter(subset["family"].astype(str))
        for family, count in counts.most_common():
            rows.append(
                {
                    "model": model,
                    "row_type": "family",
                    "key": family,
                    "count": count,
                    "denominator": denominator,
                    "fraction": count / denominator,
                }
            )
        coordinate_counts: dict[str, int] = {}
        for coordinate in EXTENDED_BASIS:
            coordinate_counts[coordinate] = int(
                subset["support"].map(lambda value: coordinate in json.loads(value)).sum()
            )
            rows.append(
                {
                    "model": model,
                    "row_type": "coordinate",
                    "key": coordinate,
                    "count": coordinate_counts[coordinate],
                    "denominator": denominator,
                    "fraction": coordinate_counts[coordinate] / denominator,
                }
            )
        exact_dcf_count = int(counts.get(family_name(MAIN_BASIS), 0))
        strong_recovery = bool(
            denominator == 5
            and exact_dcf_count >= 4
            and all(coordinate_counts[name] >= 4 for name in MAIN_BASIS)
        )
        decisions[model] = {
            "selected_exact_dcf_family_outer_folds": exact_dcf_count,
            "main_coordinate_inclusion_outer_folds": {
                name: coordinate_counts[name] for name in MAIN_BASIS
            },
            "strong_recovery_rule": (
                "exact affine DCF support selected in >=4/5 outer folds and each main "
                "coordinate included in >=4/5 outer folds"
            ),
            "strong_recovery_supported": strong_recovery,
            "outer_fold_recurrence_is_not_independent_binomial_evidence": True,
        }
    return pd.DataFrame(rows), decisions


def fit_pooled_equations(
    frame: pd.DataFrame,
    outer_equations: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, subset in outer_equations.groupby("model", sort=True):
        if model == "condition_only_anchor":
            support = (X_P, X_T)
            space = "predeclared_anchor"
        elif model == "dcf_anchor":
            support = MAIN_BASIS
            space = "predeclared_anchor"
        else:
            ranked = (
                subset.groupby("family", sort=False)
                .agg(
                    count=("family", "size"),
                    mean_inner_rmse=("mean_winner_inner_article_macro_rmse", "mean"),
                )
                .reset_index()
                .sort_values(
                    ["count", "mean_inner_rmse", "family"],
                    ascending=[False, True, True],
                    kind="stable",
                )
            )
            selected_family = str(ranked.iloc[0]["family"])
            support = tuple(
                json.loads(subset.loc[subset["family"].eq(selected_family), "support"].iloc[0])
            )
            space = str(subset["search_space"].iloc[0])
        fitted = fit_affine_support(frame, support)
        rows.append(
            _equation_row(
                model=model,
                search_space=space,
                outer_fold="pooled_descriptive_refit",
                fitted=fitted,
                selection={
                    "held_out_predictions_generated_by_this_fit": False,
                    "family_selected_without_outer_test_error": True,
                },
            )
        )
    return pd.DataFrame(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _portable_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ARCHIVE_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(_safe_json(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _prepare_output_dir(output_dir: Path) -> Path:
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use a new run-scoped directory."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _render_summary(
    *,
    metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    recurrence_decisions: dict[str, object],
    profile: RuntimeProfile,
    analyzed_outer_folds: Sequence[int],
    claim_eligible_run: bool,
) -> str:
    lines = [
        "# Guided DCF-like BMS summary",
        "",
        f"Runtime profile: `{profile.name}`; analyzed outer folds: {list(analyzed_outer_folds)}.",
        "",
        "BMS proposed affine supports over fixed, dimensionless coordinates. Formula-family "
        "selection used inner article folds; coefficients were re-fitted on complete outer-training "
        "articles with article-balanced physical constraints.",
        "",
        "## Outer-OOF metrics",
        "",
        _markdown_table(metrics),
        "",
    ]
    if not comparisons.empty:
        lines.extend(
            ["## Paired article comparisons", "", _markdown_table(comparisons), ""]
        )
    lines.extend(
        [
            "## Recovery decisions",
            "",
            "```json",
            json.dumps(_safe_json(recurrence_decisions), indent=2, ensure_ascii=False),
            "```",
            "",
            "## Claim boundary",
            "",
            "This is guided, physically constrained recovery of an empirical DCF-like scaling "
            "family. The coordinates, reference scales, basis library, and grammar were fixed "
            "before search. These results cannot establish a de novo universal adsorption law, "
            "a saturation capacity, or an equilibrium constant.",
            "",
        ]
    )
    if not claim_eligible_run:
        lines.extend(
            [
                "This run is an integration/stability audit and is not eligible for a final "
                "scientific claim. Use the frozen `full` settings, canonical data/folds, four "
                "inner folds, canonical BMS seeds, and at least 2000 bootstrap replicates.",
                "",
            ]
        )
    return "\n".join(lines)


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without pandas' optional tabulate dependency."""

    if frame.empty:
        return "_No rows._"

    def cell(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            text = f"{float(value):.6g}"
        else:
            text = str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--fold-registry", type=Path, default=DEFAULT_FOLD_REGISTRY)
    parser.add_argument("--decision-file", type=Path, default=DEFAULT_DECISION_FILE)
    parser.add_argument(
        "--bms-source",
        type=Path,
        default=DEFAULT_BMS_SOURCE,
        help="Path to the separately installed machine-scientist checkout.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--search-space",
        choices=("strict", "extended", "both"),
        default="strict",
    )
    parser.add_argument(
        "--runtime-profile",
        choices=tuple(RUNTIME_PROFILES),
        default="screening",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--selection-tolerance", type=float, default=0.02)
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--bms-seeds", type=int, nargs="+")
    parser.add_argument("--allow-data-drift", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not 0.0 <= args.selection_tolerance <= 0.25:
        raise ValueError("--selection-tolerance must be between 0 and 0.25.")
    if args.inner_folds < 2:
        raise ValueError("--inner-folds must be at least 2.")
    profile = RUNTIME_PROFILES[args.runtime_profile]
    bms_seeds = tuple(args.bms_seeds or profile.bms_seeds)
    if not bms_seeds:
        raise ValueError("At least one BMS seed is required.")
    bootstrap_replicates = int(args.bootstrap_replicates or profile.bootstrap_replicates)
    if bootstrap_replicates < 20:
        raise ValueError("--bootstrap-replicates must be at least 20.")

    requested_spaces = (
        ["strict", "extended"] if args.search_space == "both" else [args.search_space]
    )
    bms_source = args.bms_source.resolve()
    priors = {
        name: _resolve_prior(SEARCH_SPACES[name], bms_source)
        for name in requested_spaces
    }
    strict_canonical = not args.allow_data_drift
    core, _, cohort_audit = load_paired_cohorts(
        args.records,
        strict_canonical=strict_canonical,
    )
    registry = load_frozen_fold_registry(
        args.fold_registry,
        core,
        seed=args.seed,
        strict_canonical=strict_canonical,
    )
    frame = attach_outer_folds(core, registry).reset_index(drop=True)
    frame["record_index"] = np.arange(len(frame), dtype=int)
    frame = transform_dimensionless(frame)
    all_outer_folds = [
        int(value) for value in sorted(frame[OUTER_FOLD].astype(int).unique())
    ]
    outer_limit = profile.outer_folds or len(all_outer_folds)
    analyzed_outer_folds = all_outer_folds[:outer_limit]
    analyzed_inner_folds = min(profile.inner_folds or args.inner_folds, args.inner_folds)
    claim_eligible_run = bool(
        profile.claim_eligible
        and not args.allow_data_drift
        and args.seed == DEFAULT_SEED
        and args.inner_folds == 4
        and tuple(bms_seeds) == tuple(profile.bms_seeds)
        and math.isclose(args.selection_tolerance, 0.02, rel_tol=0.0, abs_tol=1e-12)
        and bootstrap_replicates >= 2000
        and len(analyzed_outer_folds) == 5
        and analyzed_inner_folds == 4
    )
    full_inner_registry = build_inner_fold_registry(
        frame,
        seed=args.seed,
        inner_folds=args.inner_folds,
    )

    output_dir = _prepare_output_dir(args.output_dir)
    decision = json.loads(args.decision_file.read_text(encoding="utf-8"))
    gate_audit = {
        "scientific_scope": "dcf_like_empirical_scaling_audit",
        "runtime_profile": profile.name,
        "global_saturation_identifiability_gate_required": False,
        "reason": "scope_does_not_claim_global_saturation_law",
        "legacy_full_profile_bms_allowed": bool(decision.get("full_profile_bms_allowed", False)),
        "legacy_bms_stop_reason": decision.get("bms_stop_reason"),
        "saturation_mechanism_claim_allowed": False,
        "override_used": False,
        "decision_file": _portable_path(args.decision_file),
        "decision_file_sha256": _sha256(args.decision_file.resolve()),
    }
    _write_json(output_dir / "bms_gate_audit.json", gate_audit)
    registry.to_csv(output_dir / "outer_fold_registry.csv", index=False)
    full_inner_registry.to_csv(output_dir / "inner_fold_registry.csv", index=False)

    combined: dict[str, list[dict[str, object]]] = {
        "candidate_catalog": [],
        "inner_family_scores": [],
        "inner_local_winners": [],
        "outer_equations": [],
        "predictions": [],
    }
    try:
        anchors = run_anchor_models(frame, analyzed_outer_folds=analyzed_outer_folds)
        combined["outer_equations"].extend(anchors["outer_equations"])
        combined["predictions"].extend(anchors["predictions"])
        for name in requested_spaces:
            result = run_search_space(
                frame,
                full_inner_registry,
                space=SEARCH_SPACES[name],
                profile=profile,
                analyzed_outer_folds=analyzed_outer_folds,
                analyzed_inner_folds=analyzed_inner_folds,
                bms_seeds=bms_seeds,
                bms_source=bms_source,
                tolerance_ratio=args.selection_tolerance,
                quiet=args.quiet,
            )
            for key in combined:
                combined[key].extend(result[key])
    except Exception as exc:
        _write_json(
            output_dir / "run_failed.json",
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        raise

    candidate_catalog = pd.DataFrame(combined["candidate_catalog"])
    inner_scores = pd.DataFrame(combined["inner_family_scores"])
    inner_winners = pd.DataFrame(combined["inner_local_winners"])
    outer_equations = pd.DataFrame(combined["outer_equations"])
    predictions = pd.DataFrame(combined["predictions"])
    candidate_catalog.to_csv(output_dir / "candidate_catalog.csv", index=False)
    inner_scores.to_csv(output_dir / "inner_family_scores.csv", index=False)
    inner_winners.to_csv(output_dir / "inner_local_winners.csv", index=False)
    outer_equations.to_csv(output_dir / "outer_fold_equations.csv", index=False)
    predictions.to_csv(output_dir / "oof_predictions.csv", index=False)

    expected_records = int(frame[OUTER_FOLD].isin(analyzed_outer_folds).sum())
    for model, subset in predictions.groupby("model"):
        if len(subset) != expected_records or subset[RECORD].duplicated().any():
            raise AssertionError(
                f"OOF coverage failure for {model}: rows={len(subset)}, expected={expected_records}."
            )

    metrics, comparisons, metric_payload = summarize_predictions(
        predictions,
        bootstrap_replicates=bootstrap_replicates,
        seed=args.seed,
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    _write_json(output_dir / "metrics.json", metric_payload)
    recurrence, recurrence_decisions = build_recurrence(
        outer_equations,
        analyzed_outer_folds=analyzed_outer_folds,
    )
    recurrence.to_csv(output_dir / "formula_recurrence.csv", index=False)
    pooled = fit_pooled_equations(frame, outer_equations)
    pooled.to_csv(output_dir / "pooled_descriptive_equations.csv", index=False)

    extended_upgrade = {
        "evaluated": False,
        "supported": False,
        "rule": (
            "predeclared interaction family selected in >=4/5 outer folds and the paired "
            "extended-minus-strict article-bootstrap CI upper bound is <0"
        ),
    }
    if {"bms_strict", "bms_extended"}.issubset(set(outer_equations["model"])):
        extended_subset = outer_equations.loc[outer_equations["model"].eq("bms_extended")]
        interaction_count = int(
            extended_subset["support"].map(
                lambda value: bool(set(json.loads(value)).intersection({X_SP, X_P2, X_S2}))
            ).sum()
        )
        comparison = comparisons.loc[
            comparisons["comparison"].eq("bms_extended_minus_bms_strict")
        ]
        ci_upper = float(comparison.iloc[0]["article_cluster_95ci_high_mmol_g"])
        extended_upgrade.update(
            {
                "evaluated": len(analyzed_outer_folds) == 5,
                "interaction_selected_outer_folds": interaction_count,
                "paired_ci_upper_mmol_g": ci_upper,
                "supported": bool(
                    len(analyzed_outer_folds) == 5 and interaction_count >= 4 and ci_upper < 0
                ),
            }
        )

    decision_payload = {
        "scope": "guided_dcf_like_empirical_scaling",
        "runtime_profile": profile.name,
        "claim_eligible_runtime": claim_eligible_run,
        "complete_five_outer_folds": len(analyzed_outer_folds) == 5,
        "recovery": recurrence_decisions,
        "extended_family_upgrade": extended_upgrade,
        "saturation_mechanism_claim_allowed": False,
        "de_novo_universal_law_claim_allowed": False,
    }
    _write_json(output_dir / "discovery_decision.json", decision_payload)
    summary = _render_summary(
        metrics=metrics,
        comparisons=comparisons,
        recurrence_decisions=recurrence_decisions,
        profile=profile,
        analyzed_outer_folds=analyzed_outer_folds,
        claim_eligible_run=claim_eligible_run,
    )
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")

    code_files = [
        Path(__file__).resolve(),
        MODULE_ROOT / "bms_adapter.py",
        MODULE_ROOT / "evaluation_protocol.py",
    ]
    output_files = sorted(
        path for path in output_dir.iterdir() if path.is_file() and path.name != "run_manifest.json"
    )
    manifest = {
        "status": "complete",
        "run_kind": "guided_dcf_like_bms",
        "scientific_scope": "empirical_scaling_not_saturation_discovery",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "executable": "python",
        },
        "input": {
            **cohort_audit,
            "records_path": _portable_path(args.records),
            "records_sha256": _sha256(args.records.resolve()),
            "fold_registry_path": _portable_path(args.fold_registry),
            "fold_registry_sha256": _sha256(args.fold_registry.resolve()),
            "analysis_tier": ANALYSIS_TIER,
            "records": len(frame),
            "articles": int(frame[PAPER].nunique()),
        },
        "dimensionless_coordinates": {
            X_S: "ln(S_BET / [1000 m^2 g^-1])",
            X_P: "ln(P / [1 bar])",
            X_T: "1000 K * (1/T - 1/[298.15 K])",
            "target": "ln(q / [1 mmol g^-1])",
        },
        "protocol": {
            "seed": args.seed,
            "runtime_profile": asdict(profile),
            "claim_eligible_run": claim_eligible_run,
            "requested_search_spaces": requested_spaces,
            "analyzed_outer_folds": analyzed_outer_folds,
            "configured_inner_folds": args.inner_folds,
            "analyzed_inner_folds": analyzed_inner_folds,
            "bms_seeds": list(bms_seeds),
            "bms_source": _portable_path(bms_source),
            "selection_tolerance_ratio": args.selection_tolerance,
            "selection_metric": "inner article-macro RMSE in raw uptake units",
            "outer_metric": "concatenated article-held-out article-macro RMSE",
            "article_balanced_search_resampling": True,
            "article_balanced_bounded_outer_refit": True,
            "outer_test_used_for_selection": False,
            "search_spaces": {name: asdict(SEARCH_SPACES[name]) for name in requested_spaces},
            "priors": {
                name: {"path": _portable_path(path), "sha256": _sha256(path)}
                for name, path in priors.items()
            },
        },
        "gate_audit": gate_audit,
        "claim_boundaries": {
            "guided_not_de_novo": True,
            "global_saturation_law_not_tested": True,
            "qmax_or_K_interpretation_allowed": False,
            "primary_complete8_ann_rmse_direct_comparison_allowed": False,
        },
        "code": {
            str(path.relative_to(ARCHIVE_ROOT)): _sha256(path) for path in code_files
        },
        "outputs": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in output_files
        },
    }
    _write_json(output_dir / "run_manifest.json", manifest)
    print(summary)
    print(f"\nWrote guided DCF-like BMS run to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
