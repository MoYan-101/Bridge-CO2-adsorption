"""Leakage-safe paired controls for adding C/O/N to the black-box workflow.

This module intentionally does not call ``train_main``.  The historical main
pipeline performs random-row evaluation and its optional median imputation is
fit before splitting.  Here, every reported prediction is out-of-fold for an
entire paper and every imputer/scaler is fit inside the corresponding training
partition.

The four scientific controls require five model matrices:

``core5``
    906 rows, five structure/condition predictors.
``core8_ind``
    906 rows, eight scientific predictors plus three fixed missing indicators.
``core5_ind``
    906 rows, five predictors plus the same three missing indicators.
``complete5`` and ``complete8``
    The same 295 chemistry-complete rows, compared without imputation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

from symbolic_bms_search.evaluation_protocol import (
    paired_paper_error_delta,
    paper_balanced_weights,
    paper_macro_metrics,
    regression_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "co2_adsorption.csv"
DEFAULT_FOLD_REGISTRY = (
    PROJECT_ROOT
    / "results/frozen_runs/black_box/folds"
    / "article_outer_folds.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results/reproduced/black_box"

REQUIRED_PYTHON = (3, 11)
DEFAULT_SEED = 20260711
ANALYSIS_TIER = "homogeneous_core"

BASE_FEATURES = (
    "Sbet (m2g-1)",
    "Vtotal (cm3g-1)",
    "Vmicro (cm3g-1)",
    "P (bar)",
    "T (K)",
)
CHEMISTRY_FEATURES = ("C (%)", "O (%)", "N (%)")
MISSING_INDICATORS = ("C_missing", "O_missing", "N_missing")
LOG_FEATURES = ("Vtotal (cm3g-1)", "Vmicro (cm3g-1)", "P (bar)")
TARGET = "Uptake (mmolg-1)"
PAPER = "paper_id"
RECORD = "record_id"
SAMPLE = "sample_id"
OUTER_FOLD = "outer_fold"
LOG_EPS = 1e-8

CANONICAL_SOURCE_SHA256 = (
    "c710ca584c217b459697c62ea54dc24872ddcf19d308e89a8c9c447ecbdce070"
)
CANONICAL_FOLD_SHA256 = (
    "a2513fc04e4c91f145d0f3493276c8eb9985809a238db905ef604bab75e76a41"
)
CANONICAL_CORE_ID_SHA256 = (
    "23fd9b707d1817c5de31e03df51732a9f567ef3b58ee614c7f1703b1ab877ac1"
)
CANONICAL_COMPLETE_ID_SHA256 = (
    "5166e2c0326a93c5c22785807495625e14cc5f460f048710435eaa705be3da07"
)

SUPPORTED_MODELS = (
    "RF",
    "CatBoost",
    "DT",
    "ANN",
    "XGB",
    "SVM",
    "ElasticNet",
    "ExtraTrees",
    "HistGradientBoosting",
)


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    cohort: str
    features: tuple[str, ...]
    scientific_predictor_count: int
    technical_indicator_count: int
    impute_chemistry: bool
    description: str

    @property
    def model_matrix_width(self) -> int:
        return len(self.features)


PROFILES: tuple[ProfileSpec, ...] = (
    ProfileSpec(
        name="core5",
        cohort="core906",
        features=BASE_FEATURES,
        scientific_predictor_count=5,
        technical_indicator_count=0,
        impute_chemistry=False,
        description="906 rows: five structure/condition inputs",
    ),
    ProfileSpec(
        name="core8_ind",
        cohort="core906",
        features=BASE_FEATURES + CHEMISTRY_FEATURES + MISSING_INDICATORS,
        scientific_predictor_count=8,
        technical_indicator_count=3,
        impute_chemistry=True,
        description="906 rows: eight scientific inputs plus three missing indicators",
    ),
    ProfileSpec(
        name="core5_ind",
        cohort="core906",
        features=BASE_FEATURES + MISSING_INDICATORS,
        scientific_predictor_count=5,
        technical_indicator_count=3,
        impute_chemistry=False,
        description="906 rows: five inputs plus chemistry missingness only",
    ),
    ProfileSpec(
        name="complete5",
        cohort="complete295",
        features=BASE_FEATURES,
        scientific_predictor_count=5,
        technical_indicator_count=0,
        impute_chemistry=False,
        description="295 chemistry-complete rows: five inputs, no imputation",
    ),
    ProfileSpec(
        name="complete8",
        cohort="complete295",
        features=BASE_FEATURES + CHEMISTRY_FEATURES,
        scientific_predictor_count=8,
        technical_indicator_count=0,
        impute_chemistry=False,
        description="295 chemistry-complete rows: eight inputs, no imputation",
    ),
)
PROFILE_BY_NAME = {profile.name: profile for profile in PROFILES}

CONTRASTS = (
    {
        "contrast": "A_total_chemistry_and_missingness",
        "candidate": "core8_ind",
        "comparator": "core5",
        "interpretation": "C/O/N values plus reporting-missingness indicators",
    },
    {
        "contrast": "B_missingness_only_control",
        "candidate": "core5_ind",
        "comparator": "core5",
        "interpretation": "reporting-missingness signal without C/O/N values",
    },
    {
        "contrast": "C_chemistry_beyond_missingness",
        "candidate": "core8_ind",
        "comparator": "core5_ind",
        "interpretation": "C/O/N value increment conditional on identical indicators",
    },
    {
        "contrast": "D_measured_complete_case_chemistry",
        "candidate": "complete8",
        "comparator": "complete5",
        "interpretation": "measured C/O/N only; same 295 rows and no imputation",
    },
)

FIXED_MODEL_PARAMS: dict[str, dict[str, Any]] = {
    "RF": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 1,
        "ccp_alpha": 0.0,
    },
    "CatBoost": {
        "iterations": 500,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "random_strength": 1.0,
        "bagging_temperature": 0.0,
        "rsm": 1.0,
    },
    "DT": {"max_depth": 8, "min_samples_leaf": 1, "ccp_alpha": 0.0},
    "ANN": {
        "hidden_dims": "16,64,16",
        "dropout": 0.02,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 64,
        "epochs": 500,
        "activation": "ReLU",
        "optimizer": "AdamW",
    },
    "XGB": {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 6,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "min_child_weight": 1.0,
        "gamma": 0.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
    },
    "SVM": {
        "kernel": "rbf",
        "C": 10.0,
        "epsilon": 0.1,
        "gamma": "scale",
        "degree": 3,
        "coef0": 0.0,
    },
    "ElasticNet": {
        "alpha": 0.01,
        "l1_ratio": 0.5,
        "max_iter": 20000,
        "tol": 1e-4,
        "selection": "cyclic",
    },
    "ExtraTrees": {
        "n_estimators": 300,
        "max_depth": 10,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "ccp_alpha": 0.0,
        "bootstrap": False,
    },
    "HistGradientBoosting": {
        "loss": "squared_error",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
        # Built-in early stopping uses a row-level validation split. Keep it
        # disabled because complexity is selected by the grouped inner folds.
        "early_stopping": False,
    },
}


@dataclass
class PreparedSplit:
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test_raw: np.ndarray
    train_weight: np.ndarray
    preprocessor: "FoldPreprocessor"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _id_order_sha256(frame: pd.DataFrame) -> str:
    payload = "\n".join(frame[RECORD].astype(str).tolist()) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stable_offset(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16) % 100_000


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


def _portable_path(path: Path) -> str:
    """Represent repository files without embedding a workstation path."""

    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_value(dict(payload)), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _package_versions() -> dict[str, str | None]:
    packages = ("numpy", "pandas", "scikit-learn", "xgboost", "catboost", "torch", "optuna")
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _ensure_python_version() -> None:
    actual = sys.version_info[:2]
    if actual != REQUIRED_PYTHON:
        raise RuntimeError(
            f"This workflow is locked to Python 3.11; got {actual[0]}.{actual[1]} "
            f"from {sys.executable}."
        )


def _assert_columns(frame: pd.DataFrame, required: Iterable[str], source: Path) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns in {source}: {missing}")


def load_paired_cohorts(
    source: Path = DEFAULT_SOURCE,
    *,
    strict_canonical: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load the exact 906-row core and 295-row measured-chemistry cohort."""

    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    source_hash = _sha256(source)
    if strict_canonical and source_hash != CANONICAL_SOURCE_SHA256:
        raise ValueError(
            "Source hash differs from the paper-analysis dataset. Pass "
            "--allow-data-drift only after reviewing the changed cohort. "
            f"Expected {CANONICAL_SOURCE_SHA256}, got {source_hash}."
        )

    records = pd.read_csv(source)
    required = (
        RECORD,
        PAPER,
        SAMPLE,
        "analysis_tier",
        *BASE_FEATURES,
        *CHEMISTRY_FEATURES,
        TARGET,
    )
    _assert_columns(records, required, source)
    core = records.loc[records["analysis_tier"].eq(ANALYSIS_TIER)].copy()
    numeric = (*BASE_FEATURES, *CHEMISTRY_FEATURES, TARGET)
    for column in numeric:
        core[column] = pd.to_numeric(core[column], errors="coerce")

    if core.empty:
        raise ValueError(f"No rows matched analysis_tier == {ANALYSIS_TIER!r}.")
    if core[RECORD].isna().any() or not core[RECORD].is_unique:
        raise ValueError("record_id must be non-null and unique in the core cohort.")
    if core[PAPER].isna().any():
        raise ValueError("paper_id must be non-null in the core cohort.")
    if core[[*BASE_FEATURES, TARGET]].isna().any().any():
        bad = core[[*BASE_FEATURES, TARGET]].isna().sum()
        raise ValueError(f"Base predictors/target contain missing values: {bad.to_dict()}")
    if (core[TARGET] < 0).any():
        raise ValueError("log1p target transform requires nonnegative uptake values.")
    if (core[list(LOG_FEATURES)] < 0).any().any():
        raise ValueError("Log-transformed predictors must be nonnegative.")

    for chemistry, indicator in zip(CHEMISTRY_FEATURES, MISSING_INDICATORS):
        core[indicator] = core[chemistry].isna().astype("int8")
    complete = core.loc[core[list(CHEMISTRY_FEATURES)].notna().all(axis=1)].copy()

    core = core.reset_index(drop=True)
    complete = complete.reset_index(drop=True)
    core_hash = _id_order_sha256(core)
    complete_hash = _id_order_sha256(complete)
    if strict_canonical:
        expected = {
            "core rows": (len(core), 906),
            "core papers": (core[PAPER].nunique(), 68),
            "complete rows": (len(complete), 295),
            "complete papers": (complete[PAPER].nunique(), 34),
        }
        mismatches = [f"{key}: got {got}, expected {want}" for key, (got, want) in expected.items() if got != want]
        if mismatches:
            raise ValueError("Canonical cohort mismatch: " + "; ".join(mismatches))
        if core_hash != CANONICAL_CORE_ID_SHA256 or complete_hash != CANONICAL_COMPLETE_ID_SHA256:
            raise ValueError(
                "Canonical record order changed; paired comparisons require a reviewed, frozen cohort."
            )

    chemistry_sum = complete[list(CHEMISTRY_FEATURES)].sum(axis=1)
    missing_pattern = core[list(MISSING_INDICATORS)].astype(str).agg("".join, axis=1)
    audit: dict[str, Any] = {
        "source_path": _portable_path(source),
        "source_sha256": source_hash,
        "selection": f"analysis_tier == {ANALYSIS_TIER!r}",
        "core_rows": len(core),
        "core_papers": int(core[PAPER].nunique()),
        "core_material_keys": int(_material_keys(core).nunique()),
        "complete_rows": len(complete),
        "complete_papers": int(complete[PAPER].nunique()),
        "complete_material_keys": int(_material_keys(complete).nunique()),
        "core_record_order_sha256": core_hash,
        "complete_record_order_sha256": complete_hash,
        "chemistry_missing_rows": {
            column: int(core[column].isna().sum()) for column in CHEMISTRY_FEATURES
        },
        "missing_patterns_C_O_N_1_is_missing": {
            str(key): int(value) for key, value in missing_pattern.value_counts().sort_index().items()
        },
        "partial_chemistry_rows": int(
            (core[list(CHEMISTRY_FEATURES)].isna().any(axis=1)
             & core[list(CHEMISTRY_FEATURES)].notna().any(axis=1)).sum()
        ),
        "chemistry_values_outside_0_100": int(
            ((complete[list(CHEMISTRY_FEATURES)] < 0)
             | (complete[list(CHEMISTRY_FEATURES)] > 100)).any(axis=1).sum()
        ),
        "chemistry_sum_above_100_01_rows": int((chemistry_sum > 100.01).sum()),
        "chemistry_sum_max": float(chemistry_sum.max()),
        "aggregate_duplicate_inputs": False,
    }
    return core, complete, audit


def load_frozen_fold_registry(
    registry_path: Path,
    core: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    strict_canonical: bool = True,
) -> pd.DataFrame:
    """Load the existing paper-to-fold mapping and validate complete coverage."""

    registry_path = Path(registry_path).resolve()
    if not registry_path.is_file():
        raise FileNotFoundError(registry_path)
    registry_hash = _sha256(registry_path)
    if strict_canonical and registry_hash != CANONICAL_FOLD_SHA256:
        raise ValueError(
            "Frozen fold registry hash changed. Review the new paper assignment or pass "
            f"--allow-data-drift. Expected {CANONICAL_FOLD_SHA256}, got {registry_hash}."
        )
    registry = pd.read_csv(registry_path)
    _assert_columns(registry, ("analysis_tier", "seed", OUTER_FOLD, PAPER), registry_path)
    registry = registry.loc[registry["analysis_tier"].eq(ANALYSIS_TIER)].copy()
    registry[PAPER] = registry[PAPER].astype(str)
    if registry.empty or registry[PAPER].duplicated().any():
        raise ValueError("Each homogeneous-core paper must occur exactly once in the fold registry.")
    registry_seeds = set(pd.to_numeric(registry["seed"], errors="raise").astype(int))
    if registry_seeds != {int(seed)}:
        raise ValueError(f"Fold registry seed {sorted(registry_seeds)} does not match --seed {seed}.")
    expected_papers = set(core[PAPER].astype(str))
    observed_papers = set(registry[PAPER])
    if observed_papers != expected_papers:
        raise ValueError(
            "Fold registry/core paper mismatch: "
            f"missing={sorted(expected_papers - observed_papers)}, "
            f"extra={sorted(observed_papers - expected_papers)}"
        )
    folds = sorted(pd.to_numeric(registry[OUTER_FOLD], errors="raise").astype(int).unique())
    if strict_canonical and folds != [1, 2, 3, 4, 5]:
        raise ValueError(f"Expected frozen folds [1,2,3,4,5], got {folds}.")
    return registry.sort_values([OUTER_FOLD, PAPER]).reset_index(drop=True)


def attach_outer_folds(frame: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    mapping = registry[[PAPER, OUTER_FOLD]].copy()
    mapping[PAPER] = mapping[PAPER].astype(str)
    tagged = frame.copy()
    tagged[PAPER] = tagged[PAPER].astype(str)
    tagged = tagged.merge(mapping, on=PAPER, how="left", validate="many_to_one", sort=False)
    if tagged[OUTER_FOLD].isna().any():
        raise AssertionError("Some records were not assigned to an outer paper fold.")
    tagged[OUTER_FOLD] = tagged[OUTER_FOLD].astype(int)
    return tagged


def _material_keys(frame: pd.DataFrame) -> pd.Series:
    sample = frame[SAMPLE].astype("string")
    missing = sample.isna() | sample.str.strip().eq("")
    fallback = "record::" + frame[RECORD].astype(str)
    return sample.where(~missing, fallback).astype(str).rename("material_key")


def fit_unique_material_medians(train: pd.DataFrame) -> tuple[dict[str, float], dict[str, int]]:
    """Fit C/O/N medians on unique training materials, never on repeated P/T rows."""

    working = train[[RECORD, SAMPLE, *CHEMISTRY_FEATURES]].copy()
    working["material_key"] = _material_keys(train).to_numpy()
    medians: dict[str, float] = {}
    observed_counts: dict[str, int] = {}
    for column in CHEMISTRY_FEATURES:
        per_material: list[float] = []
        for _, values in working.groupby("material_key", sort=False)[column]:
            observed = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
            if observed.size == 0:
                continue
            if not np.allclose(observed, observed[0], rtol=0.0, atol=1e-10):
                raise ValueError(f"{column} varies within one material in a training fold.")
            per_material.append(float(observed[0]))
        if not per_material:
            raise ValueError(f"No observed training-material values are available for {column}.")
        medians[column] = float(np.median(np.asarray(per_material, dtype=float)))
        observed_counts[column] = len(per_material)
    return medians, observed_counts


class FoldPreprocessor:
    """Fold-local chemistry imputation, log transforms, and X/y scaling."""

    def __init__(self, profile: ProfileSpec, *, log_eps: float = LOG_EPS):
        self.profile = profile
        self.log_eps = float(log_eps)
        self.chemistry_medians: dict[str, float] | None = None
        self.observed_material_counts: dict[str, int] = {}
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.fitted = False

    def _raw_matrix(self, frame: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        matrix = frame.loc[:, list(self.profile.features)].copy()
        if self.profile.impute_chemistry:
            if fitting:
                self.chemistry_medians, self.observed_material_counts = fit_unique_material_medians(frame)
            if self.chemistry_medians is None:
                raise RuntimeError("Chemistry imputer has not been fit.")
            for column in CHEMISTRY_FEATURES:
                matrix[column] = matrix[column].fillna(self.chemistry_medians[column])
        elif self.profile.cohort == "complete295" and any(
            column in matrix.columns for column in CHEMISTRY_FEATURES
        ):
            if matrix[list(CHEMISTRY_FEATURES)].isna().any().any():
                raise AssertionError("complete295 paths must contain measured C/O/N and never impute.")

        for column in LOG_FEATURES:
            if column in matrix.columns:
                values = pd.to_numeric(matrix[column], errors="coerce").to_numpy(dtype=float)
                matrix[column] = np.log(np.clip(values, self.log_eps, None))
        values = matrix.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            locations = np.argwhere(~np.isfinite(values))[:5].tolist()
            raise ValueError(
                f"Non-finite values remain in profile {self.profile.name}; first positions={locations}."
            )
        return matrix

    def fit(self, train: pd.DataFrame) -> "FoldPreprocessor":
        matrix = self._raw_matrix(train, fitting=True)
        target = pd.to_numeric(train[TARGET], errors="raise").to_numpy(dtype=float)
        target_model = np.log1p(target).reshape(-1, 1)
        if not np.isfinite(target_model).all():
            raise ValueError("Non-finite transformed targets in training fold.")
        self.x_scaler.fit(matrix.to_numpy(dtype=float))
        self.y_scaler.fit(target_model)
        self.fitted = True
        return self

    def transform_x(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fit before transform_x.")
        matrix = self._raw_matrix(frame, fitting=False)
        transformed = self.x_scaler.transform(matrix.to_numpy(dtype=float))
        if transformed.shape[1] != self.profile.model_matrix_width:
            raise AssertionError("Model matrix width changed across folds.")
        if not np.isfinite(transformed).all():
            raise ValueError("Non-finite standardized inputs.")
        return transformed.astype(np.float32)

    def transform_y(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fit before transform_y.")
        target = pd.to_numeric(frame[TARGET], errors="raise").to_numpy(dtype=float)
        transformed = self.y_scaler.transform(np.log1p(target).reshape(-1, 1)).ravel()
        return transformed.astype(np.float32)

    def inverse_y(self, prediction_model: Sequence[float] | np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fit before inverse_y.")
        prediction = np.asarray(prediction_model, dtype=float).reshape(-1, 1)
        log_prediction = self.y_scaler.inverse_transform(prediction).ravel()
        raw = np.expm1(log_prediction)
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite raw-unit predictions after inverse transform.")
        return raw

    def audit_row(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        *,
        scope: str,
        outer_fold: int,
        inner_fold: int | None,
    ) -> dict[str, Any]:
        overlap = set(train[PAPER].astype(str)).intersection(test[PAPER].astype(str))
        if overlap:
            raise AssertionError(f"Paper leakage in {scope}: {sorted(overlap)}")
        row: dict[str, Any] = {
            "profile": self.profile.name,
            "cohort": self.profile.cohort,
            "scope": scope,
            "outer_fold": int(outer_fold),
            "inner_fold": inner_fold,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_papers": int(train[PAPER].nunique()),
            "test_papers": int(test[PAPER].nunique()),
            "paper_overlap_count": 0,
            "imputer_fit_scope": (
                "unique_materials_in_training_partition"
                if self.profile.impute_chemistry
                else "not_used"
            ),
            "feature_order": json.dumps(list(self.profile.features)),
            "matrix_width": self.profile.model_matrix_width,
        }
        for column in CHEMISTRY_FEATURES:
            short = column.split()[0]
            row[f"{short}_train_missing_rows"] = int(train[column].isna().sum())
            row[f"{short}_test_missing_rows"] = int(test[column].isna().sum())
            row[f"{short}_median"] = (
                self.chemistry_medians[column] if self.chemistry_medians is not None else np.nan
            )
            row[f"{short}_observed_train_materials"] = self.observed_material_counts.get(column, 0)
        return row


def make_inner_fold_assignments(
    outer_train: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
) -> pd.DataFrame:
    papers = np.asarray(sorted(outer_train[PAPER].astype(str).unique()), dtype=object)
    if not 2 <= n_splits <= len(papers):
        raise ValueError(f"inner folds must be in [2, {len(papers)}], got {n_splits}.")
    rng = np.random.default_rng(seed)
    shuffled = papers.copy()
    rng.shuffle(shuffled)
    mapping: dict[str, int] = {}
    for fold, fold_papers in enumerate(np.array_split(shuffled, n_splits), start=1):
        mapping.update({str(paper): fold for paper in fold_papers})
    assigned = outer_train[[RECORD, PAPER]].copy()
    assigned["inner_fold"] = assigned[PAPER].astype(str).map(mapping).astype(int)
    if assigned[RECORD].duplicated().any() or assigned["inner_fold"].isna().any():
        raise AssertionError("Every outer-training record must receive one inner fold.")
    return assigned


def _training_weights(frame: pd.DataFrame, weighting: str) -> np.ndarray:
    if weighting == "paper":
        return paper_balanced_weights(frame[PAPER]).astype(np.float32)
    if weighting == "row":
        return np.ones(len(frame), dtype=np.float32)
    raise ValueError(f"Unknown sample weighting: {weighting}")


def prepare_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    profile: ProfileSpec,
    *,
    weighting: str,
) -> PreparedSplit:
    overlap = set(train[PAPER].astype(str)).intersection(test[PAPER].astype(str))
    if overlap:
        raise AssertionError(f"Train/test paper overlap: {sorted(overlap)}")
    preprocessor = FoldPreprocessor(profile).fit(train)
    return PreparedSplit(
        train_frame=train,
        test_frame=test,
        x_train=preprocessor.transform_x(train),
        x_test=preprocessor.transform_x(test),
        y_train=preprocessor.transform_y(train),
        y_test_raw=test[TARGET].to_numpy(dtype=float),
        train_weight=_training_weights(train, weighting),
        preprocessor=preprocessor,
    )


class _TorchANNAdapter:
    def __init__(self, model: Any):
        self.model = model

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        self.model.eval()
        with torch.no_grad():
            prediction = self.model(torch.as_tensor(x, dtype=torch.float32)).cpu().numpy()
        return np.asarray(prediction, dtype=float).ravel()


def _parse_hidden_dims(value: str | Sequence[int]) -> tuple[int, ...]:
    if isinstance(value, str):
        raw = [item.strip() for item in value.split(",") if item.strip()]
    else:
        raw = list(value)
    dims = tuple(int(item) for item in raw)
    if not dims or any(item <= 0 for item in dims):
        raise ValueError(f"Invalid ANN hidden_dims: {value!r}")
    return dims


def _fit_torch_ann(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    params: Mapping[str, Any],
    *,
    seed: int,
) -> _TorchANNAdapter:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from regression_fitting.models.model_ann import ANNRegression

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ANNRegression(
        input_dim=x.shape[1],
        output_dim=1,
        hidden_dims=_parse_hidden_dims(params["hidden_dims"]),
        dropout=float(params["dropout"]),
        activation=str(params["activation"]),
        random_seed=seed,
    ).to("cpu")
    optimizer_name = str(params.get("optimizer", "AdamW")).lower()
    optimizer_class = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    dataset = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1),
        torch.as_tensor(sample_weight, dtype=torch.float32).reshape(-1, 1),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=int(params["batch_size"]),
        shuffle=True,
        generator=generator,
    )
    model.train()
    for _ in range(int(params["epochs"])):
        for x_batch, y_batch, weight_batch in loader:
            prediction = model(x_batch)
            squared = (prediction - y_batch).square()
            loss = (squared * weight_batch).sum() / weight_batch.sum().clamp_min(1e-12)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return _TorchANNAdapter(model)


def fit_estimator(
    model_name: str,
    params: Mapping[str, Any],
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    *,
    seed: int,
    threads: int,
) -> Any:
    """Fit one model with a uniform single-output/sample-weight interface."""

    params = dict(params)
    seed = int(seed)
    if model_name == "RF":
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            **params,
            random_state=seed,
            n_jobs=threads,
        )
    elif model_name == "DT":
        from sklearn.tree import DecisionTreeRegressor

        model = DecisionTreeRegressor(**params, random_state=seed)
    elif model_name == "XGB":
        from xgboost import XGBRegressor

        model = XGBRegressor(
            **params,
            random_state=seed,
            n_jobs=threads,
            objective="reg:squarederror",
            tree_method="hist",
            verbosity=0,
        )
    elif model_name == "CatBoost":
        from catboost import CatBoostRegressor

        model = CatBoostRegressor(
            **params,
            random_seed=seed,
            thread_count=threads,
            loss_function="RMSE",
            verbose=False,
            allow_writing_files=False,
        )
    elif model_name == "SVM":
        from sklearn.svm import SVR

        model = SVR(**params)
    elif model_name == "ElasticNet":
        from sklearn.linear_model import ElasticNet

        model = ElasticNet(**params, random_state=seed)
    elif model_name == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesRegressor

        model = ExtraTreesRegressor(
            **params,
            random_state=seed,
            n_jobs=threads,
        )
    elif model_name == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(**params, random_state=seed)
    elif model_name == "ANN":
        return _fit_torch_ann(x, y, sample_weight, params, seed=seed)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    model.fit(x, y, sample_weight=sample_weight)
    return model


def suggest_model_params(trial: Any, model_name: str) -> dict[str, Any]:
    """Search spaces mirror the established black-box model families."""

    if model_name == "RF":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 9),
            "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.03),
        }
    if model_name == "DT":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 9),
            "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.03),
        }
    if model_name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 5.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 5.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
            "rsm": trial.suggest_float("rsm", 0.6, 1.0),
        }
    if model_name == "XGB":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1e-1, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 10.0, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0),
            "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
    if model_name == "SVM":
        kernel = trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"])
        result: dict[str, Any] = {
            "kernel": kernel,
            "C": trial.suggest_float("C", 1e-2, 300.0, log=True),
            "epsilon": trial.suggest_float("epsilon", 1e-3, 1.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-5, 1e-1, log=True),
            "degree": 3,
            "coef0": 0.0,
        }
        if kernel == "poly":
            result["degree"] = trial.suggest_int("degree", 2, 6)
            result["coef0"] = trial.suggest_float("coef0", 0.0, 2.0)
        elif kernel == "sigmoid":
            result["coef0"] = trial.suggest_float("coef0", 0.0, 2.0)
        return result
    if model_name == "ANN":
        return {
            "hidden_dims": trial.suggest_categorical(
                "hidden_dims",
                ["8,8", "16,16", "8,16,8", "16,32,16", "16,64,16", "16,32,64,32,16"],
            ),
            "dropout": trial.suggest_float("dropout", 0.0, 0.1),
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 5e-4, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
            "epochs": 500,
            "activation": trial.suggest_categorical("activation", ["ReLU", "leakyrelu"]),
            "optimizer": "AdamW",
        }
    if model_name == "ElasticNet":
        return {
            "alpha": trial.suggest_float("alpha", 1e-6, 10.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 1.0),
            "max_iter": 20000,
            "tol": 1e-4,
            "selection": "cyclic",
        }
    if model_name == "ExtraTrees":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 9),
            "max_features": trial.suggest_float("max_features", 0.5, 1.0),
            "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.03),
            "bootstrap": False,
        }
    if model_name == "HistGradientBoosting":
        return {
            "loss": "squared_error",
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_iter": trial.suggest_int("max_iter", 100, 500),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 63),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 40),
            "l2_regularization": trial.suggest_float(
                "l2_regularization", 1e-8, 10.0, log=True
            ),
            # Do not use sklearn's row-random validation split inside the
            # article-grouped nested evaluation.
            "early_stopping": False,
        }
    raise ValueError(model_name)


def _predict_raw(model: Any, split: PreparedSplit) -> np.ndarray:
    prediction_model = np.asarray(model.predict(split.x_test), dtype=float).ravel()
    if len(prediction_model) != len(split.test_frame):
        raise AssertionError("Prediction length does not match test rows.")
    return split.preprocessor.inverse_y(prediction_model)


def _overfit_penalized_objective(
    validation_rmse: float,
    training_rmse: float,
    alpha: float,
) -> dict[str, float]:
    """Return a scale-free one-sided train/validation overfit penalty.

    The base and training errors are paper-macro RMSE values in raw uptake
    units.  ``alpha=0`` exactly recovers validation-only model selection.
    """

    validation_rmse = float(validation_rmse)
    training_rmse = float(training_rmse)
    alpha = float(alpha)
    if not np.isfinite(validation_rmse) or validation_rmse < 0:
        raise ValueError(f"Invalid validation RMSE: {validation_rmse!r}")
    if not np.isfinite(training_rmse) or training_rmse < 0:
        raise ValueError(f"Invalid training RMSE: {training_rmse!r}")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError(f"overfit_penalty_alpha must be finite and >= 0; got {alpha!r}")

    ratio = validation_rmse / max(training_rmse, 1e-12)
    excess_ratio = max(ratio - 1.0, 0.0)
    penalty = validation_rmse * alpha * excess_ratio
    return {
        "validation_paper_macro_rmse": validation_rmse,
        "training_paper_macro_rmse": training_rmse,
        "overfit_ratio": ratio,
        "overfit_excess_ratio": excess_ratio,
        "overfit_penalty_alpha": alpha,
        "overfit_penalty": penalty,
        "selection_objective": validation_rmse + penalty,
    }


def tune_nested(
    model_name: str,
    inner_splits: Sequence[PreparedSplit],
    *,
    trials: int,
    seed: int,
    threads: int,
    optuna_jobs: int,
    study_dir: Path,
    overfit_penalty_alpha: float,
) -> tuple[dict[str, Any], dict[str, float]]:
    import optuna

    if trials <= 0:
        raise ValueError("--tune-trials must be positive in nested mode.")
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: Any) -> float:
        params = suggest_model_params(trial, model_name)
        pieces: list[pd.DataFrame] = []
        train_macro_rmse_by_fold: list[float] = []
        try:
            for inner_index, split in enumerate(inner_splits, start=1):
                model_seed = seed + inner_index
                model = fit_estimator(
                    model_name,
                    params,
                    split.x_train,
                    split.y_train,
                    split.train_weight,
                    seed=model_seed,
                    threads=threads,
                )
                predicted = _predict_raw(model, split)
                predicted_train = split.preprocessor.inverse_y(
                    np.asarray(model.predict(split.x_train), dtype=float).ravel()
                )
                train_macro = paper_macro_metrics(
                    split.train_frame[TARGET].to_numpy(dtype=float),
                    predicted_train,
                    split.train_frame[PAPER],
                )
                train_macro_rmse_by_fold.append(
                    float(train_macro["paper_macro_rmse"])
                )
                pieces.append(
                    pd.DataFrame(
                        {
                            "observed": split.y_test_raw,
                            "predicted": predicted,
                            PAPER: split.test_frame[PAPER].astype(str).to_numpy(),
                        }
                    )
                )
            oof = pd.concat(pieces, ignore_index=True)
            macro = paper_macro_metrics(oof["observed"], oof["predicted"], oof[PAPER])
            row = regression_metrics(oof["observed"], oof["predicted"])
            diagnostics = _overfit_penalized_objective(
                validation_rmse=float(macro["paper_macro_rmse"]),
                training_rmse=float(np.mean(train_macro_rmse_by_fold)),
                alpha=overfit_penalty_alpha,
            )
            trial.set_user_attr("inner_oof_row_rmse", row["rmse"])
            trial.set_user_attr("inner_oof_paper_macro_rmse", macro["paper_macro_rmse"])
            trial.set_user_attr(
                "inner_train_paper_macro_rmse",
                diagnostics["training_paper_macro_rmse"],
            )
            for key in (
                "overfit_ratio",
                "overfit_excess_ratio",
                "overfit_penalty_alpha",
                "overfit_penalty",
                "selection_objective",
            ):
                trial.set_user_attr(key, diagnostics[key])
            return diagnostics["selection_objective"]
        except Exception as exc:
            trial.set_user_attr("failure", f"{type(exc).__name__}: {exc}")
            raise

    study.optimize(
        objective,
        n_trials=int(trials),
        n_jobs=max(1, int(optuna_jobs)),
        catch=(Exception,),
        gc_after_trial=True,
        show_progress_bar=False,
    )
    completed = [
        trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    study_dir.mkdir(parents=True, exist_ok=True)
    _atomic_csv(study_dir / "trials.csv", study.trials_dataframe())
    if not completed:
        raise RuntimeError(f"No completed Optuna trials for {model_name}; see {study_dir / 'trials.csv'}")
    best = suggest_model_params(study.best_trial, model_name)
    # ``suggest_model_params`` returns fixed conditional/default keys that may
    # not be present in best_params (for example SVM degree); reconstructing it
    # from the frozen best trial keeps the estimator schema complete.
    _atomic_json(
        study_dir / "best.json",
        {
            "objective": float(study.best_value),
            "selection_diagnostics": {
                key: float(study.best_trial.user_attrs[key])
                for key in (
                    "inner_oof_paper_macro_rmse",
                    "inner_train_paper_macro_rmse",
                    "overfit_ratio",
                    "overfit_excess_ratio",
                    "overfit_penalty_alpha",
                    "overfit_penalty",
                    "selection_objective",
                )
            },
            "params": best,
            "trial": study.best_trial.number,
        },
    )
    diagnostics = {
        key: float(study.best_trial.user_attrs[key])
        for key in (
            "inner_oof_paper_macro_rmse",
            "inner_train_paper_macro_rmse",
            "overfit_ratio",
            "overfit_excess_ratio",
            "overfit_penalty_alpha",
            "overfit_penalty",
            "selection_objective",
        )
    }
    return best, diagnostics


def _parse_models(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(SUPPORTED_MODELS)
    aliases = {name.lower(): name for name in SUPPORTED_MODELS}
    aliases.update(
        {
            "cat": "CatBoost",
            "catboost": "CatBoost",
            "xgboost": "XGB",
            "enet": "ElasticNet",
            "elastic": "ElasticNet",
            "extra": "ExtraTrees",
            "extratreesregressor": "ExtraTrees",
            "histgb": "HistGradientBoosting",
            "hgbr": "HistGradientBoosting",
            "histgradientboostingregressor": "HistGradientBoosting",
        }
    )
    selected: list[str] = []
    for token in raw.split(","):
        key = token.strip().lower()
        if key not in aliases:
            raise ValueError(f"Unknown model {token!r}; choose {SUPPORTED_MODELS} or all.")
        canonical = aliases[key]
        if canonical not in selected:
            selected.append(canonical)
    if not selected:
        raise ValueError("At least one model is required.")
    return selected


def _parse_profiles(raw: str) -> list[ProfileSpec]:
    if raw.strip().lower() == "all":
        return list(PROFILES)
    selected: list[ProfileSpec] = []
    for token in raw.split(","):
        key = token.strip().lower()
        if key not in PROFILE_BY_NAME:
            raise ValueError(
                f"Unknown profile {token!r}; choose {tuple(PROFILE_BY_NAME)} or all."
            )
        profile = PROFILE_BY_NAME[key]
        if profile not in selected:
            selected.append(profile)
    if not selected:
        raise ValueError("At least one profile is required.")
    return selected


def _profile_manifest(
    core: pd.DataFrame,
    complete: pd.DataFrame,
    profiles: Sequence[ProfileSpec] = PROFILES,
) -> pd.DataFrame:
    cohorts = {"core906": core, "complete295": complete}
    rows = []
    for profile in profiles:
        frame = cohorts[profile.cohort]
        rows.append(
            {
                "profile": profile.name,
                "cohort": profile.cohort,
                "rows": len(frame),
                "papers": int(frame[PAPER].nunique()),
                "scientific_predictor_count": profile.scientific_predictor_count,
                "technical_indicator_count": profile.technical_indicator_count,
                "model_matrix_width": profile.model_matrix_width,
                "impute_chemistry": profile.impute_chemistry,
                "feature_order": json.dumps(list(profile.features)),
                "description": profile.description,
            }
        )
    return pd.DataFrame(rows)


def _fold_registry_artifact(core: pd.DataFrame, complete: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    for cohort_name, frame in (("core906", core), ("complete295", complete)):
        piece = frame[[RECORD, PAPER, OUTER_FOLD]].copy()
        piece.insert(0, "cohort", cohort_name)
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def _cohort_summary(core: pd.DataFrame, complete: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, frame in (("core906", core), ("complete295", complete)):
        row: dict[str, Any] = {
            "cohort": name,
            "rows": len(frame),
            "papers": int(frame[PAPER].nunique()),
            "materials": int(_material_keys(frame).nunique()),
            "record_order_sha256": _id_order_sha256(frame),
        }
        for column in CHEMISTRY_FEATURES:
            row[f"{column}_missing"] = int(frame[column].isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _metrics_for_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, profile), subset in predictions.groupby(["model", "profile"], sort=False):
        row_metrics = regression_metrics(subset["observed"], subset["predicted"])
        macro = paper_macro_metrics(subset["observed"], subset["predicted"], subset[PAPER])
        rows.append(
            {
                "model": model,
                "profile": profile,
                "cohort": PROFILE_BY_NAME[profile].cohort,
                "rows": len(subset),
                "papers": int(subset[PAPER].nunique()),
                **{f"row_{key}": value for key, value in row_metrics.items()},
                **macro,
                "negative_prediction_count": int((subset["predicted"] < 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def _paper_errors(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, profile, paper), subset in predictions.groupby(
        ["model", "profile", PAPER], sort=False
    ):
        residual = subset["predicted"].to_numpy() - subset["observed"].to_numpy()
        rows.append(
            {
                "model": model,
                "profile": profile,
                PAPER: paper,
                "rows": len(subset),
                "rmse": float(np.sqrt(np.mean(np.square(residual)))),
                "mae": float(np.mean(np.abs(residual))),
                "median_ae": float(np.median(np.abs(residual))),
            }
        )
    return pd.DataFrame(rows)


def _paired_comparisons(
    predictions: pd.DataFrame,
    models: Sequence[str],
    *,
    replicates: int,
    seed: int,
    contrasts: Sequence[Mapping[str, str]] = CONTRASTS,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model in models:
        model_predictions = predictions.loc[predictions["model"].eq(model)]
        for contrast_index, contrast in enumerate(contrasts):
            candidate = str(contrast["candidate"])
            comparator = str(contrast["comparator"])
            candidate_frame = model_predictions.loc[
                model_predictions["profile"].eq(candidate),
                [RECORD, PAPER, OUTER_FOLD, "observed", "predicted"],
            ].rename(columns={"predicted": "candidate_prediction"})
            comparator_frame = model_predictions.loc[
                model_predictions["profile"].eq(comparator),
                [RECORD, PAPER, OUTER_FOLD, "observed", "predicted"],
            ].rename(
                columns={
                    "predicted": "comparator_prediction",
                    "observed": "comparator_observed",
                    PAPER: "comparator_paper",
                    OUTER_FOLD: "comparator_outer_fold",
                }
            )
            paired = candidate_frame.merge(
                comparator_frame,
                on=RECORD,
                how="inner",
                validate="one_to_one",
            )
            if len(paired) != len(candidate_frame) or len(paired) != len(comparator_frame):
                raise AssertionError(f"Contrast {contrast['contrast']} is not record-paired.")
            if not np.allclose(paired["observed"], paired["comparator_observed"]):
                raise AssertionError("Observed targets differ inside a paired contrast.")
            if not paired[PAPER].astype(str).equals(paired["comparator_paper"].astype(str)):
                raise AssertionError("paper_id differs inside a paired contrast.")
            if not paired[OUTER_FOLD].equals(paired["comparator_outer_fold"]):
                raise AssertionError("Outer folds differ inside a paired contrast.")

            result = paired_paper_error_delta(
                paired,
                observed_col="observed",
                prediction_a_col="candidate_prediction",
                prediction_b_col="comparator_prediction",
                paper_col=PAPER,
                replicates=replicates,
                seed=seed + contrast_index,
            )
            paper_delta = []
            for _, subset in paired.groupby(PAPER, sort=False):
                observed = subset["observed"].to_numpy(dtype=float)
                candidate_rmse = float(
                    np.sqrt(np.mean(np.square(observed - subset["candidate_prediction"])))
                )
                comparator_rmse = float(
                    np.sqrt(np.mean(np.square(observed - subset["comparator_prediction"])))
                )
                paper_delta.append(candidate_rmse - comparator_rmse)
            rows.append(
                {
                    "model": model,
                    **contrast,
                    "rows": len(paired),
                    "papers": int(paired[PAPER].nunique()),
                    "delta_definition": "paper_macro_RMSE(candidate)-paper_macro_RMSE(comparator)",
                    "negative_delta_means": "candidate_improves",
                    "delta_paper_macro_rmse": result["estimate"],
                    "ci_95_low": result["ci_low"],
                    "ci_95_high": result["ci_high"],
                    "papers_candidate_better": int(np.sum(np.asarray(paper_delta) < 0)),
                    "papers_comparator_better": int(np.sum(np.asarray(paper_delta) > 0)),
                    "papers_tied": int(np.sum(np.asarray(paper_delta) == 0)),
                }
            )
    columns = [
        "model",
        "contrast",
        "candidate",
        "comparator",
        "interpretation",
        "rows",
        "papers",
        "delta_definition",
        "negative_delta_means",
        "delta_paper_macro_rmse",
        "ci_95_low",
        "ci_95_high",
        "papers_candidate_better",
        "papers_comparator_better",
        "papers_tied",
    ]
    return pd.DataFrame(rows, columns=columns)


def _validate_prediction_coverage(
    predictions: pd.DataFrame,
    models: Sequence[str],
    cohorts: Mapping[str, pd.DataFrame],
    profiles: Sequence[ProfileSpec] = PROFILES,
) -> None:
    if predictions.duplicated(["model", "profile", RECORD]).any():
        raise AssertionError("A model/profile/record has more than one OOF prediction.")
    for model in models:
        for profile in profiles:
            subset = predictions.loc[
                predictions["model"].eq(model) & predictions["profile"].eq(profile.name)
            ]
            expected = cohorts[profile.cohort]
            if len(subset) != len(expected):
                raise AssertionError(
                    f"Incomplete OOF coverage for {model}/{profile.name}: "
                    f"{len(subset)} != {len(expected)}"
                )
            if set(subset[RECORD]) != set(expected[RECORD]):
                raise AssertionError(f"Wrong record IDs for {model}/{profile.name}.")


def run_experiment(args: argparse.Namespace) -> Path:
    _ensure_python_version()
    models = _parse_models(args.models)
    if "XGB" in models:
        # On macOS arm64, loading PyTorch (used by ANN) before XGBoost can
        # leave two incompatible OpenMP runtimes in the process.  The failure
        # is delayed until XGBoost creates its first worker mutex, so an
        # ``--models all`` run otherwise dies only after completing ANN.
        # Preload XGBoost before any estimator is fitted, matching the guard
        # used by paired_chemistry_shap.py.
        import xgboost  # noqa: F401

    profiles = _parse_profiles(args.profiles)
    selected_profile_names = {profile.name for profile in profiles}
    contrasts = tuple(
        contrast
        for contrast in CONTRASTS
        if contrast["candidate"] in selected_profile_names
        and contrast["comparator"] in selected_profile_names
    )
    source = Path(args.source).resolve()
    fold_path = Path(args.fold_registry).resolve()
    strict = not bool(args.allow_data_drift)
    core, complete, data_audit = load_paired_cohorts(source, strict_canonical=strict)
    registry = load_frozen_fold_registry(
        fold_path,
        core,
        seed=args.seed,
        strict_canonical=strict,
    )
    core = attach_outer_folds(core, registry)
    complete = attach_outer_folds(complete, registry)
    cohorts = {"core906": core, "complete295": complete}
    fold_ids = sorted(core[OUTER_FOLD].unique())

    if args.output_dir:
        output = Path(args.output_dir).resolve()
    else:
        run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        output = Path(args.output_root).resolve() / run_id
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty; refusing to overwrite: {output}")
    output.mkdir(parents=True, exist_ok=True)

    resolved_config = {
        "source": _portable_path(source),
        "fold_registry": _portable_path(fold_path),
        "output": _portable_path(output),
        "models": models,
        "profiles": [asdict(profile) for profile in profiles],
        "contrasts": list(contrasts),
        "tuning": args.tuning,
        "tune_trials": args.tune_trials,
        "inner_folds": args.inner_folds,
        "outer_folds": fold_ids,
        "bootstrap_replicates": args.bootstrap_replicates,
        "seed": args.seed,
        "sample_weighting": args.sample_weighting,
        "threads": args.threads,
        "optuna_jobs": args.optuna_jobs,
        "overfit_penalty": {
            "alpha": args.overfit_penalty_alpha,
            "definition": (
                "validation_paper_macro_rmse * "
                "[1 + alpha * max(validation/training - 1, 0)]"
            ),
            "training_error": "mean inner-fold training paper-macro RMSE",
            "validation_error": "pooled inner-OOF paper-macro RMSE",
        },
        "preprocessing": {
            "chemistry_indicators": "created from raw NaN before imputation",
            "chemistry_imputer": "training-partition unique-material median",
            "log_features": list(LOG_FEATURES),
            "log_epsilon": LOG_EPS,
            "input_scaler": "training-partition StandardScaler",
            "target_transform": "log1p then training-partition StandardScaler",
            "aggregate_duplicate_inputs": False,
        },
    }
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(_json_value(resolved_config), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    _atomic_json(output / "data_audit.json", data_audit)
    _atomic_csv(output / "paired_core_906.csv", core.drop(columns=[OUTER_FOLD]))
    _atomic_csv(output / "paired_complete_295.csv", complete.drop(columns=[OUTER_FOLD]))
    _atomic_csv(
        output / "profile_manifest.csv",
        _profile_manifest(core, complete, profiles),
    )
    _atomic_csv(output / "cohort_summary.csv", _cohort_summary(core, complete))
    _atomic_csv(output / "fold_registry.csv", _fold_registry_artifact(core, complete))

    manifest: dict[str, Any] = {
        "completed": False,
        "started_at": datetime.now().astimezone().isoformat(),
        "python": sys.version,
        "executable": "python",
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "package_versions": _package_versions(),
        "source_sha256": _sha256(source),
        "fold_registry_sha256": _sha256(fold_path),
        "runner_sha256": _sha256(Path(__file__).resolve()),
        "data_audit": data_audit,
        "configuration": resolved_config,
    }
    _atomic_json(output / "run_manifest.json", manifest)
    # A killed or preprocessing-failed run remains explicitly incomplete and
    # still has a machine-readable failure ledger, even before model fitting.
    _atomic_json(output / "failures.json", {"failures": []})

    outer_cache: dict[tuple[str, int], PreparedSplit] = {}
    inner_cache: dict[tuple[str, int], list[PreparedSplit]] = {}
    preprocessing_rows: list[dict[str, Any]] = []
    inner_assignment_rows: list[pd.DataFrame] = []

    selected_cohorts = {profile.cohort for profile in profiles}
    for cohort_name, cohort in cohorts.items():
        if cohort_name not in selected_cohorts:
            continue
        for outer_fold in fold_ids:
            outer_train = cohort.loc[cohort[OUTER_FOLD].ne(outer_fold)].copy()
            assignment = make_inner_fold_assignments(
                outer_train,
                n_splits=args.inner_folds,
                seed=args.seed + outer_fold + _stable_offset(cohort_name),
            )
            assignment.insert(0, "cohort", cohort_name)
            assignment.insert(1, OUTER_FOLD, outer_fold)
            inner_assignment_rows.append(assignment)
    _atomic_csv(
        output / "inner_fold_registry.csv",
        pd.concat(inner_assignment_rows, ignore_index=True),
    )

    for profile in profiles:
        cohort = cohorts[profile.cohort]
        for outer_fold in fold_ids:
            train = cohort.loc[cohort[OUTER_FOLD].ne(outer_fold)].copy()
            test = cohort.loc[cohort[OUTER_FOLD].eq(outer_fold)].copy()
            split = prepare_split(train, test, profile, weighting=args.sample_weighting)
            outer_cache[(profile.name, outer_fold)] = split
            preprocessing_rows.append(
                split.preprocessor.audit_row(
                    train,
                    test,
                    scope="outer",
                    outer_fold=outer_fold,
                    inner_fold=None,
                )
            )
            if args.tuning == "nested":
                assignments = next(
                    item
                    for item in inner_assignment_rows
                    if item["cohort"].iloc[0] == profile.cohort
                    and int(item[OUTER_FOLD].iloc[0]) == outer_fold
                )
                tagged_train = train.merge(
                    assignments[[RECORD, "inner_fold"]],
                    on=RECORD,
                    how="left",
                    validate="one_to_one",
                    sort=False,
                )
                prepared_inner: list[PreparedSplit] = []
                for inner_fold in sorted(tagged_train["inner_fold"].unique()):
                    inner_train = tagged_train.loc[tagged_train["inner_fold"].ne(inner_fold)].drop(
                        columns=["inner_fold"]
                    )
                    inner_test = tagged_train.loc[tagged_train["inner_fold"].eq(inner_fold)].drop(
                        columns=["inner_fold"]
                    )
                    inner_split = prepare_split(
                        inner_train,
                        inner_test,
                        profile,
                        weighting=args.sample_weighting,
                    )
                    prepared_inner.append(inner_split)
                    preprocessing_rows.append(
                        inner_split.preprocessor.audit_row(
                            inner_train,
                            inner_test,
                            scope="inner",
                            outer_fold=outer_fold,
                            inner_fold=int(inner_fold),
                        )
                    )
                inner_cache[(profile.name, outer_fold)] = prepared_inner
    _atomic_csv(output / "imputer_audit.csv", pd.DataFrame(preprocessing_rows))

    prediction_rows: list[pd.DataFrame] = []
    fold_metric_rows: list[dict[str, Any]] = []
    best_param_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    total_fits = len(models) * len(profiles) * len(fold_ids)
    fit_counter = 0
    try:
        for model_name in models:
            for profile in profiles:
                for outer_fold in fold_ids:
                    fit_counter += 1
                    print(
                        f"[PAIRED] {fit_counter}/{total_fits} model={model_name} "
                        f"profile={profile.name} outer_fold={outer_fold}",
                        flush=True,
                    )
                    split = outer_cache[(profile.name, outer_fold)]
                    tuning_seed = args.seed + outer_fold * 1000 + _stable_offset(model_name)
                    if args.tuning == "nested":
                        params, selection_diagnostics = tune_nested(
                            model_name,
                            inner_cache[(profile.name, outer_fold)],
                            trials=args.tune_trials,
                            seed=tuning_seed,
                            threads=args.threads,
                            optuna_jobs=args.optuna_jobs,
                            study_dir=(
                                output
                                / "tuning"
                                / model_name
                                / profile.name
                                / f"outer_fold_{outer_fold}"
                            ),
                            overfit_penalty_alpha=args.overfit_penalty_alpha,
                        )
                    else:
                        params = dict(FIXED_MODEL_PARAMS[model_name])
                        selection_diagnostics = {
                            "inner_oof_paper_macro_rmse": np.nan,
                            "inner_train_paper_macro_rmse": np.nan,
                            "overfit_ratio": np.nan,
                            "overfit_excess_ratio": np.nan,
                            "overfit_penalty_alpha": 0.0,
                            "overfit_penalty": np.nan,
                            "selection_objective": np.nan,
                        }
                    # The seed must not depend on the position of a model in
                    # --models: an XGB-only run and an `all` run should fit the
                    # same XGB realization for a given outer fold.
                    model_seed = args.seed + outer_fold * 100 + _stable_offset(model_name)
                    model = fit_estimator(
                        model_name,
                        params,
                        split.x_train,
                        split.y_train,
                        split.train_weight,
                        seed=model_seed,
                        threads=args.threads,
                    )
                    predicted = _predict_raw(model, split)
                    fold_predictions = pd.DataFrame(
                        {
                            "model": model_name,
                            "profile": profile.name,
                            "cohort": profile.cohort,
                            RECORD: split.test_frame[RECORD].to_numpy(),
                            PAPER: split.test_frame[PAPER].astype(str).to_numpy(),
                            SAMPLE: split.test_frame[SAMPLE].to_numpy(),
                            OUTER_FOLD: int(outer_fold),
                            "observed": split.y_test_raw,
                            "predicted": predicted,
                            "residual": predicted - split.y_test_raw,
                        }
                    )
                    prediction_rows.append(fold_predictions)
                    row_metrics = regression_metrics(split.y_test_raw, predicted)
                    macro = paper_macro_metrics(
                        split.y_test_raw,
                        predicted,
                        split.test_frame[PAPER],
                    )
                    fold_metric_rows.append(
                        {
                            "model": model_name,
                            "profile": profile.name,
                            "cohort": profile.cohort,
                            OUTER_FOLD: outer_fold,
                            "test_rows": len(split.test_frame),
                            "test_papers": int(split.test_frame[PAPER].nunique()),
                            **{f"row_{key}": value for key, value in row_metrics.items()},
                            **macro,
                            "negative_prediction_count": int((predicted < 0).sum()),
                        }
                    )
                    best_param_rows.append(
                        {
                            "model": model_name,
                            "profile": profile.name,
                            OUTER_FOLD: outer_fold,
                            "tuning": args.tuning,
                            **selection_diagnostics,
                            "params": json.dumps(_json_value(params), sort_keys=True),
                            "model_seed": model_seed,
                            "tuning_seed": tuning_seed,
                        }
                    )
                    _atomic_csv(
                        output / "oof_predictions.partial.csv",
                        pd.concat(prediction_rows, ignore_index=True),
                    )
                    _atomic_csv(output / "fold_metrics.partial.csv", pd.DataFrame(fold_metric_rows))
                    _atomic_csv(output / "fold_best_params.partial.csv", pd.DataFrame(best_param_rows))
    except Exception as exc:
        failures.append(
            {
                "fit_counter": fit_counter,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "timestamp": datetime.now().astimezone().isoformat(),
            }
        )
        _atomic_json(output / "failures.json", {"failures": failures})
        manifest["failure"] = failures[-1]
        manifest["finished_at"] = datetime.now().astimezone().isoformat()
        _atomic_json(output / "run_manifest.json", manifest)
        raise

    predictions = pd.concat(prediction_rows, ignore_index=True)
    _validate_prediction_coverage(predictions, models, cohorts, profiles)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    best_params = pd.DataFrame(best_param_rows)
    summary = _metrics_for_predictions(predictions)
    paper_errors = _paper_errors(predictions)
    paired = _paired_comparisons(
        predictions,
        models,
        replicates=args.bootstrap_replicates,
        seed=args.seed,
        contrasts=contrasts,
    )

    _atomic_csv(output / "oof_predictions.csv", predictions)
    _atomic_csv(output / "fold_metrics.csv", fold_metrics)
    _atomic_csv(output / "fold_best_params.csv", best_params)
    _atomic_csv(output / "summary_metrics.csv", summary)
    _atomic_csv(output / "paper_errors.csv", paper_errors)
    _atomic_csv(output / "paired_comparisons.csv", paired)
    _atomic_json(output / "failures.json", {"failures": []})
    for partial in (
        output / "oof_predictions.partial.csv",
        output / "fold_metrics.partial.csv",
        output / "fold_best_params.partial.csv",
    ):
        if partial.exists():
            partial.unlink()

    manifest["completed"] = True
    manifest["finished_at"] = datetime.now().astimezone().isoformat()
    manifest["artifacts"] = sorted(path.name for path in output.iterdir())
    manifest["headline_metric"] = "pooled OOF paper_macro_rmse"
    manifest["paired_delta_sign"] = "candidate - comparator; negative means improvement"
    _atomic_json(output / "run_manifest.json", manifest)
    _atomic_json(
        output / "completion.json",
        {
            "completed": True,
            "output": _portable_path(output),
            "models": models,
            "profiles": [profile.name for profile in profiles],
            "prediction_rows": len(predictions),
            "overfit_penalty_alpha": args.overfit_penalty_alpha,
        },
    )
    print(f"[DONE] Paired comparison artifacts => {output}", flush=True)
    return output


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run four paper-grouped, leakage-safe C/O/N paired controls."
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--fold-registry", default=str(DEFAULT_FOLD_REGISTRY))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--models",
        default="XGB",
        help=(
            "Comma-separated RF,CatBoost,DT,ANN,XGB,SVM,ElasticNet,ExtraTrees,"
            "HistGradientBoosting, or all (default: XGB)."
        ),
    )
    parser.add_argument(
        "--profiles",
        default="all",
        help=(
            "Comma-separated core5,core8_ind,core5_ind,complete5,complete8, "
            "or all (default: all)."
        ),
    )
    parser.add_argument("--tuning", choices=("fixed", "nested"), default="nested")
    parser.add_argument("--tune-trials", type=int, default=50)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample-weighting", choices=("paper", "row"), default="paper")
    parser.add_argument("--threads", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--optuna-jobs", type=int, default=1)
    parser.add_argument(
        "--overfit-penalty-alpha",
        type=float,
        default=0.0,
        help=(
            "One-sided scale-free train/validation overfit penalty applied to "
            "the grouped nested selection objective (default: 0)."
        ),
    )
    parser.add_argument(
        "--allow-data-drift",
        action="store_true",
        help="Disable canonical hashes/counts after manually reviewing changed input data.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.inner_folds < 2:
        parser.error("--inner-folds must be at least 2.")
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive.")
    if args.threads < 1 or args.optuna_jobs < 1:
        parser.error("--threads and --optuna-jobs must be positive.")
    if args.tuning == "nested" and args.tune_trials < 1:
        parser.error("--tune-trials must be positive in nested mode.")
    if not np.isfinite(args.overfit_penalty_alpha) or args.overfit_penalty_alpha < 0:
        parser.error("--overfit-penalty-alpha must be finite and >= 0.")
    if args.tuning != "nested" and args.overfit_penalty_alpha != 0:
        parser.error("--overfit-penalty-alpha is only valid with --tuning nested.")
    try:
        run_experiment(args)
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
