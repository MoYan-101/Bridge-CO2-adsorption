"""Article-grouped, foldwise SHAP for a completed paired-chemistry run.

The completed paired run stores fold-specific hyperparameters and seeds, but
not fitted estimators.  This module reconstructs each requested outer-fold
model from ``fold_best_params.csv``, verifies its predictions against the
frozen OOF payload, and explains only records from the held-out articles.

SHAP values are first produced on the standardized log1p target used by the
model.  They are then multiplied by the outer-fold target-scaler standard
deviation, which puts additive contributions on a common ``log1p(q)`` scale.
No result is written into the completed source-run directory.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from regression_fitting.paired_chemistry_comparison import (
    CHEMISTRY_FEATURES,
    DEFAULT_FOLD_REGISTRY,
    DEFAULT_SEED,
    DEFAULT_SOURCE,
    LOG_FEATURES,
    OUTER_FOLD,
    PAPER,
    PROFILE_BY_NAME,
    RECORD,
    SAMPLE,
    SUPPORTED_MODELS,
    TARGET,
    _predict_raw,
    attach_outer_folds,
    fit_estimator,
    load_frozen_fold_registry,
    load_paired_cohorts,
    prepare_split,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = (
    PROJECT_ROOT / "results/frozen_runs/black_box/complete8/lambda_0p07"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results/reproduced/shap"
DEFAULT_PROFILES = ("core8_ind", "complete8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "xgboost",
        "catboost",
        "torch",
        "shap",
    )
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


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
            raise ValueError(
                f"Unknown model {token!r}; choose {SUPPORTED_MODELS} or all."
            )
        canonical = aliases[key]
        if canonical not in selected:
            selected.append(canonical)
    if not selected:
        raise ValueError("At least one model is required.")
    return selected


def _parse_profiles(raw: str) -> list[str]:
    selected: list[str] = []
    for token in raw.split(","):
        profile = token.strip()
        if profile not in PROFILE_BY_NAME:
            raise ValueError(
                f"Unknown profile {profile!r}; choose {tuple(PROFILE_BY_NAME)}."
            )
        if profile not in selected:
            selected.append(profile)
    if not selected:
        raise ValueError("At least one profile is required.")
    return selected


def _parse_folds(raw: str, available: Sequence[int]) -> list[int]:
    available = [int(value) for value in available]
    if raw.strip().lower() == "all":
        return available
    selected = []
    for token in raw.split(","):
        fold = int(token.strip())
        if fold not in available:
            raise ValueError(f"Unknown outer fold {fold}; available folds={available}.")
        if fold not in selected:
            selected.append(fold)
    if not selected:
        raise ValueError("At least one outer fold is required.")
    return selected


def _stable_seed(*parts: Any) -> int:
    payload = "::".join(str(part) for part in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def _balanced_indices(
    frame: pd.DataFrame,
    size: int,
    *,
    seed: int,
) -> np.ndarray:
    """Select rows without replacement using inverse article-frequency weights."""

    if size <= 0 or size >= len(frame):
        return np.arange(len(frame), dtype=int)
    papers = frame[PAPER].astype(str)
    counts = papers.value_counts()
    probabilities = papers.map(lambda value: 1.0 / counts[value]).to_numpy(
        dtype=float, copy=True
    )
    probabilities /= probabilities.sum()
    rng = np.random.default_rng(seed)
    return np.sort(
        rng.choice(len(frame), size=int(size), replace=False, p=probabilities)
    )


def _as_matrix(values: Any, n_rows: int, n_features: int) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError(f"Expected one output, got {len(values)} SHAP arrays.")
        values = values[0]
    array = np.asarray(values, dtype=float)
    array = np.squeeze(array)
    if array.ndim == 1 and n_rows == 1 and array.size == n_features:
        array = array.reshape(1, n_features)
    if array.shape != (n_rows, n_features):
        raise ValueError(
            f"Unexpected SHAP shape {array.shape}; expected {(n_rows, n_features)}."
        )
    return array


def _scalar_expected_value(value: Any) -> float:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != 1:
        raise ValueError(f"Expected one SHAP base value, got shape {array.shape}.")
    return float(array[0])


def _tree_shap_xgb(
    model: Any,
    x_test: np.ndarray,
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, str]:
    """Use XGBoost native TreeSHAP; shap.TreeExplainer 0.49/XGB 3.2 is broken."""

    import xgboost as xgb

    matrix = xgb.DMatrix(x_test, feature_names=list(feature_names))
    contributions = np.asarray(
        model.get_booster().predict(matrix, pred_contribs=True), dtype=float
    )
    if contributions.shape != (len(x_test), len(feature_names) + 1):
        raise ValueError(f"Unexpected XGBoost contribution shape: {contributions.shape}")
    return contributions[:, :-1], contributions[:, -1], "xgboost_native_treeshap"


def _tree_shap_catboost(
    model: Any,
    x_test: np.ndarray,
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, str]:
    from catboost import Pool

    pool = Pool(x_test, feature_names=list(feature_names))
    contributions = np.asarray(
        model.get_feature_importance(pool, type="ShapValues"), dtype=float
    )
    if contributions.shape != (len(x_test), len(feature_names) + 1):
        raise ValueError(f"Unexpected CatBoost contribution shape: {contributions.shape}")
    return contributions[:, :-1], contributions[:, -1], "catboost_native_treeshap"


def _tree_shap_sklearn(
    model: Any,
    x_test: np.ndarray,
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, str]:
    import shap

    explainer = shap.TreeExplainer(model)
    values = _as_matrix(
        explainer.shap_values(x_test, check_additivity=False),
        len(x_test),
        len(feature_names),
    )
    base = np.full(len(x_test), _scalar_expected_value(explainer.expected_value))
    return values, base, "shap_treeexplainer_tree_path_dependent"


def _deep_shap_ann(
    model: Any,
    x_train: np.ndarray,
    train_frame: pd.DataFrame,
    x_test: np.ndarray,
    feature_names: Sequence[str],
    *,
    background_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    import shap
    import torch

    background_indices = _balanced_indices(train_frame, background_rows, seed=seed)
    background = torch.as_tensor(x_train[background_indices], dtype=torch.float32)
    test = torch.as_tensor(x_test, dtype=torch.float32)
    model.model.eval()
    explainer = shap.DeepExplainer(model.model, background)
    try:
        raw_values = explainer.shap_values(test, check_additivity=False)
    except TypeError:
        raw_values = explainer.shap_values(test)
    values = _as_matrix(raw_values, len(x_test), len(feature_names))
    base = np.full(len(x_test), _scalar_expected_value(explainer.expected_value))
    return values, base, "shap_deepexplainer_training_only_background"


def _kernel_shap_svm(
    model: Any,
    x_train: np.ndarray,
    train_frame: pd.DataFrame,
    x_test: np.ndarray,
    feature_names: Sequence[str],
    *,
    background_rows: int,
    kernel_nsamples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    import shap

    background_indices = _balanced_indices(train_frame, background_rows, seed=seed)
    background = x_train[background_indices]
    np.random.seed(seed)
    explainer = shap.KernelExplainer(model.predict, background)
    raw_values = explainer.shap_values(x_test, nsamples=int(kernel_nsamples), silent=True)
    values = _as_matrix(raw_values, len(x_test), len(feature_names))
    base = np.full(len(x_test), _scalar_expected_value(explainer.expected_value))
    return values, base, "shap_kernelexplainer_training_only_background"


def _linear_shap_elasticnet(
    model: Any,
    x_train: np.ndarray,
    train_frame: pd.DataFrame,
    x_test: np.ndarray,
    feature_names: Sequence[str],
    *,
    background_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Exact linear contributions around a training-only background mean."""

    background_indices = _balanced_indices(train_frame, background_rows, seed=seed)
    background_mean = np.asarray(x_train[background_indices], dtype=float).mean(axis=0)
    coefficients = np.asarray(model.coef_, dtype=float).reshape(-1)
    if coefficients.shape != (len(feature_names),):
        raise ValueError(f"Unexpected ElasticNet coefficient shape: {coefficients.shape}")
    intercept = float(np.asarray(model.intercept_, dtype=float).reshape(-1)[0])
    values = (np.asarray(x_test, dtype=float) - background_mean) * coefficients
    base_value = intercept + float(background_mean @ coefficients)
    base = np.full(len(x_test), base_value, dtype=float)
    return values, base, "linear_exact_training_only_background"


def explain_model(
    model_name: str,
    model: Any,
    split: Any,
    x_test: np.ndarray,
    feature_names: Sequence[str],
    *,
    background_rows: int,
    kernel_nsamples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    if model_name == "XGB":
        return _tree_shap_xgb(model, x_test, feature_names)
    if model_name == "CatBoost":
        return _tree_shap_catboost(model, x_test, feature_names)
    if model_name in {"RF", "DT", "ExtraTrees", "HistGradientBoosting"}:
        return _tree_shap_sklearn(model, x_test, feature_names)
    if model_name == "ANN":
        return _deep_shap_ann(
            model,
            split.x_train,
            split.train_frame,
            x_test,
            feature_names,
            background_rows=background_rows,
            seed=seed,
        )
    if model_name == "SVM":
        return _kernel_shap_svm(
            model,
            split.x_train,
            split.train_frame,
            x_test,
            feature_names,
            background_rows=background_rows,
            kernel_nsamples=kernel_nsamples,
            seed=seed,
        )
    if model_name == "ElasticNet":
        return _linear_shap_elasticnet(
            model,
            split.x_train,
            split.train_frame,
            x_test,
            feature_names,
            background_rows=background_rows,
            seed=seed,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def _resolve_config_path(value: Any, fallback: Path) -> Path:
    candidate = Path(str(value)).expanduser() if value else fallback
    if candidate.is_file():
        return candidate.resolve()
    if fallback.is_file():
        return fallback.resolve()
    raise FileNotFoundError(candidate)


def _portable_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _global_importance(long_values: pd.DataFrame) -> pd.DataFrame:
    per_paper = (
        long_values.groupby(["model", "profile", PAPER, "feature"], sort=False)[
            "abs_shap_log1p"
        ]
        .mean()
        .rename("paper_mean_abs_shap_log1p")
        .reset_index()
    )
    paper_macro = (
        per_paper.groupby(["model", "profile", "feature"], sort=False)[
            "paper_mean_abs_shap_log1p"
        ]
        .mean()
        .rename("paper_macro_mean_abs_shap_log1p")
    )
    row_mean = (
        long_values.groupby(["model", "profile", "feature"], sort=False)[
            "abs_shap_log1p"
        ]
        .mean()
        .rename("row_mean_abs_shap_log1p")
    )
    signed = (
        long_values.groupby(["model", "profile", "feature"], sort=False)[
            "shap_log1p"
        ]
        .mean()
        .rename("row_mean_signed_shap_log1p")
    )
    coverage = long_values.groupby(
        ["model", "profile", "feature"], sort=False
    ).agg(
        n_records=(RECORD, "nunique"),
        n_papers=(PAPER, "nunique"),
        n_outer_folds=(OUTER_FOLD, "nunique"),
    )
    result = pd.concat(
        [paper_macro, row_mean, signed, coverage], axis=1
    ).reset_index()
    result["normalized_paper_macro_share"] = result.groupby(
        ["model", "profile"], sort=False
    )["paper_macro_mean_abs_shap_log1p"].transform(lambda values: values / values.sum())
    result["rank"] = (
        result.groupby(["model", "profile"], sort=False)[
            "paper_macro_mean_abs_shap_log1p"
        ]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return result.sort_values(["model", "profile", "rank"]).reset_index(drop=True)


def _fold_importance(long_values: pd.DataFrame) -> pd.DataFrame:
    per_paper = (
        long_values.groupby(
            ["model", "profile", OUTER_FOLD, PAPER, "feature"], sort=False
        )["abs_shap_log1p"]
        .mean()
        .rename("paper_mean_abs_shap_log1p")
        .reset_index()
    )
    result = (
        per_paper.groupby(
            ["model", "profile", OUTER_FOLD, "feature"], sort=False
        )["paper_mean_abs_shap_log1p"]
        .mean()
        .rename("fold_paper_macro_mean_abs_shap_log1p")
        .reset_index()
    )
    result["rank_within_fold"] = (
        result.groupby(["model", "profile", OUTER_FOLD], sort=False)[
            "fold_paper_macro_mean_abs_shap_log1p"
        ]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return result.sort_values(
        ["model", "profile", OUTER_FOLD, "rank_within_fold"]
    ).reset_index(drop=True)


def run(args: argparse.Namespace) -> Path:
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    source_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    failures_path = run_dir / "failures.json"
    failures = (
        json.loads(failures_path.read_text(encoding="utf-8"))
        if failures_path.is_file()
        else {"failures": []}
    )
    if source_manifest.get("completed") is not True or failures.get("failures") != []:
        raise RuntimeError(f"Source run is not a completed, failure-free run: {run_dir}")

    models = _parse_models(args.models)
    profiles = _parse_profiles(args.profiles)
    if "XGB" in models:
        # On macOS arm64, importing PyTorch before XGBoost can load conflicting
        # OpenMP runtimes and segfault when the first DMatrix is constructed.
        # Preloading XGBoost keeps multi-model runs deterministic and thread-safe.
        import xgboost  # noqa: F401

    resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    source = _resolve_config_path(args.source or resolved.get("source"), DEFAULT_SOURCE)
    fold_registry_path = _resolve_config_path(
        args.fold_registry or resolved.get("fold_registry"), DEFAULT_FOLD_REGISTRY
    )
    weighting = str(resolved.get("sample_weighting", "paper"))
    seed = int(resolved.get("seed", DEFAULT_SEED))

    core, complete, data_audit = load_paired_cohorts(
        source, strict_canonical=not args.allow_data_drift
    )
    registry = load_frozen_fold_registry(
        fold_registry_path,
        core,
        seed=seed,
        strict_canonical=not args.allow_data_drift,
    )
    core = attach_outer_folds(core, registry)
    complete = attach_outer_folds(complete, registry)
    cohorts = {"core906": core, "complete295": complete}
    available_folds = sorted(int(value) for value in core[OUTER_FOLD].unique())
    folds = _parse_folds(args.outer_folds, available_folds)
    full_oof_coverage = (
        folds == available_folds and args.max_test_rows_per_fold == 0
    )
    if not full_oof_coverage and not args.output_dir:
        raise ValueError(
            "Partial/smoke runs require an explicit --output-dir so they cannot be "
            "mistaken for the full OOF attribution run."
        )

    params_frame = pd.read_csv(run_dir / "fold_best_params.csv")
    oof = pd.read_csv(run_dir / "oof_predictions.csv")
    expected_keys = {
        (model, profile, fold)
        for model in models
        for profile in profiles
        for fold in folds
    }
    observed_keys = set(
        params_frame.loc[
            params_frame["model"].isin(models)
            & params_frame["profile"].isin(profiles)
            & params_frame[OUTER_FOLD].isin(folds),
            ["model", "profile", OUTER_FOLD],
        ].itertuples(index=False, name=None)
    )
    if expected_keys != observed_keys:
        raise ValueError(
            f"Missing or unexpected fold parameter rows: missing={sorted(expected_keys-observed_keys)}, "
            f"extra={sorted(observed_keys-expected_keys)}"
        )

    if args.output_dir:
        output = Path(args.output_dir).resolve()
    else:
        output_name = (
            f"{run_dir.name}_{'-'.join(models)}_{'-'.join(profiles)}"
        )
        output = DEFAULT_OUTPUT_ROOT / output_name
    if output == run_dir or output.is_relative_to(run_dir):
        raise ValueError(
            "--output-dir must be outside the immutable completed source-run directory."
        )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty; refusing to overwrite: {output}")
    output.mkdir(parents=True, exist_ok=True)

    eligible_model_profile_rows = 0
    expected_explained_model_profile_rows = 0
    for profile_name in profiles:
        profile = PROFILE_BY_NAME[profile_name]
        cohort = cohorts[profile.cohort]
        for outer_fold in folds:
            fold_rows = int(cohort[OUTER_FOLD].eq(outer_fold).sum())
            eligible_model_profile_rows += len(models) * fold_rows
            explained_rows = (
                fold_rows
                if args.max_test_rows_per_fold == 0
                else min(fold_rows, int(args.max_test_rows_per_fold))
            )
            expected_explained_model_profile_rows += len(models) * explained_rows

    manifest: dict[str, Any] = {
        "completed": False,
        "started_at": datetime.now().astimezone().isoformat(),
        "source_run": _portable_path(run_dir),
        "source_run_manifest_sha256": _sha256(run_dir / "run_manifest.json"),
        "fold_best_params_sha256": _sha256(run_dir / "fold_best_params.csv"),
        "oof_predictions_sha256": _sha256(run_dir / "oof_predictions.csv"),
        "source_sha256": _sha256(source),
        "fold_registry_sha256": _sha256(fold_registry_path),
        "models": models,
        "profiles": profiles,
        "outer_folds": folds,
        "available_outer_folds": available_folds,
        "full_oof_coverage": full_oof_coverage,
        "eligible_outer_test_model_profile_rows": eligible_model_profile_rows,
        "expected_explained_model_profile_rows": (
            expected_explained_model_profile_rows
        ),
        "scope": "refit outer-training papers; explain outer-test rows only",
        "importance_weighting": "paper-macro mean absolute SHAP",
        "cross_model_comparison_warning": (
            "Tree, Deep, Kernel, and linear explainers use different baseline definitions; "
            "compare importance within a model/profile, not absolute SHAP magnitudes "
            "between model families."
        ),
        "shap_output_scales": ["standardized log1p(q)", "log1p(q)"],
        "background_rows": int(args.background_rows),
        "kernel_nsamples": int(args.kernel_nsamples),
        "max_test_rows_per_fold": int(args.max_test_rows_per_fold),
        "prediction_atol": float(args.prediction_atol),
        "additivity_atol": float(args.additivity_atol),
        "seed": seed,
        "threads": int(args.threads),
        "python": sys.version,
        "executable": "python",
        "platform": platform.platform(),
        "package_versions": _package_versions(),
        "data_audit": data_audit,
    }
    _atomic_json(output / "run_manifest.json", manifest)

    long_rows: list[pd.DataFrame] = []
    prediction_rows: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    total = len(expected_keys)
    counter = 0
    try:
        for model_name in models:
            for profile_name in profiles:
                profile = PROFILE_BY_NAME[profile_name]
                cohort = cohorts[profile.cohort]
                for outer_fold in folds:
                    counter += 1
                    print(
                        f"[SHAP] {counter}/{total} model={model_name} "
                        f"profile={profile_name} outer_fold={outer_fold}",
                        flush=True,
                    )
                    train = cohort.loc[cohort[OUTER_FOLD].ne(outer_fold)].copy()
                    test = cohort.loc[cohort[OUTER_FOLD].eq(outer_fold)].copy()
                    split = prepare_split(train, test, profile, weighting=weighting)
                    parameter_row = params_frame.loc[
                        params_frame["model"].eq(model_name)
                        & params_frame["profile"].eq(profile_name)
                        & params_frame[OUTER_FOLD].eq(outer_fold)
                    ]
                    if len(parameter_row) != 1:
                        raise ValueError(
                            f"Expected one parameter row for {model_name}/{profile_name}/{outer_fold}."
                        )
                    parameter_row = parameter_row.iloc[0]
                    params = json.loads(parameter_row["params"])
                    model_seed = int(parameter_row["model_seed"])
                    model = fit_estimator(
                        model_name,
                        params,
                        split.x_train,
                        split.y_train,
                        split.train_weight,
                        seed=model_seed,
                        threads=args.threads,
                    )

                    refit_raw = _predict_raw(model, split)
                    frozen = oof.loc[
                        oof["model"].eq(model_name)
                        & oof["profile"].eq(profile_name)
                        & oof[OUTER_FOLD].eq(outer_fold),
                        [RECORD, "predicted"],
                    ].copy()
                    current = pd.DataFrame(
                        {RECORD: test[RECORD].to_numpy(), "refit_predicted": refit_raw}
                    )
                    check = current.merge(
                        frozen,
                        on=RECORD,
                        how="outer",
                        validate="one_to_one",
                        indicator=True,
                    )
                    if not check["_merge"].eq("both").all():
                        raise AssertionError(
                            f"Frozen/refit record mismatch for {model_name}/{profile_name}/{outer_fold}."
                        )
                    prediction_max_abs_diff = float(
                        np.max(np.abs(check["refit_predicted"] - check["predicted"]))
                    )
                    if prediction_max_abs_diff > args.prediction_atol:
                        raise AssertionError(
                            f"Refit prediction drift {prediction_max_abs_diff:.3g} exceeds "
                            f"--prediction-atol {args.prediction_atol:.3g} for "
                            f"{model_name}/{profile_name}/{outer_fold}."
                        )

                    selected = _balanced_indices(
                        test,
                        args.max_test_rows_per_fold,
                        seed=_stable_seed(seed, model_name, profile_name, outer_fold, "test"),
                    )
                    x_explain = split.x_test[selected]
                    test_explain = test.iloc[selected].reset_index(drop=True)
                    shap_values, base_values, method = explain_model(
                        model_name,
                        model,
                        split,
                        x_explain,
                        profile.features,
                        background_rows=args.background_rows,
                        kernel_nsamples=args.kernel_nsamples,
                        seed=_stable_seed(seed, model_name, profile_name, outer_fold, "shap"),
                    )
                    model_output = np.asarray(model.predict(x_explain), dtype=float).ravel()
                    reconstructed = base_values + shap_values.sum(axis=1)
                    additivity_max_abs_error = float(
                        np.max(np.abs(reconstructed - model_output))
                    )
                    if additivity_max_abs_error > args.additivity_atol:
                        raise AssertionError(
                            f"SHAP additivity error {additivity_max_abs_error:.3g} exceeds "
                            f"--additivity-atol {args.additivity_atol:.3g} for "
                            f"{model_name}/{profile_name}/{outer_fold}."
                        )

                    y_scale = float(split.preprocessor.y_scaler.scale_[0])
                    y_mean = float(split.preprocessor.y_scaler.mean_[0])
                    shap_log1p = shap_values * y_scale
                    bias_log1p = base_values * y_scale + y_mean
                    prediction_log1p = model_output * y_scale + y_mean
                    transformed_values = split.preprocessor.x_scaler.inverse_transform(x_explain)
                    display_values = transformed_values.copy()
                    for feature_index, feature in enumerate(profile.features):
                        if feature in LOG_FEATURES:
                            display_values[:, feature_index] = np.exp(
                                transformed_values[:, feature_index]
                            )

                    prediction_rows.append(
                        pd.DataFrame(
                            {
                                "model": model_name,
                                "profile": profile_name,
                                "cohort": profile.cohort,
                                OUTER_FOLD: outer_fold,
                                RECORD: test_explain[RECORD].to_numpy(),
                                PAPER: test_explain[PAPER].astype(str).to_numpy(),
                                SAMPLE: test_explain[SAMPLE].to_numpy(),
                                "observed": test_explain[TARGET].to_numpy(dtype=float),
                                "frozen_predicted": frozen.set_index(RECORD).loc[
                                    test_explain[RECORD], "predicted"
                                ].to_numpy(dtype=float),
                                "model_output_standardized_log1p": model_output,
                                "prediction_log1p": prediction_log1p,
                                "prediction_from_log1p": np.expm1(prediction_log1p),
                                "bias_standardized_log1p": base_values,
                                "bias_log1p": bias_log1p,
                                "explainer": method,
                            }
                        )
                    )

                    for feature_index, feature in enumerate(profile.features):
                        if feature in test_explain.columns:
                            reported = pd.to_numeric(
                                test_explain[feature], errors="coerce"
                            ).to_numpy(dtype=float)
                        else:
                            reported = np.full(len(test_explain), np.nan)
                        was_missing = (
                            test_explain[feature].isna().to_numpy()
                            if feature in CHEMISTRY_FEATURES
                            else np.zeros(len(test_explain), dtype=bool)
                        )
                        feature_frame = pd.DataFrame(
                            {
                                "model": model_name,
                                "profile": profile_name,
                                "cohort": profile.cohort,
                                OUTER_FOLD: outer_fold,
                                RECORD: test_explain[RECORD].to_numpy(),
                                PAPER: test_explain[PAPER].astype(str).to_numpy(),
                                SAMPLE: test_explain[SAMPLE].to_numpy(),
                                "feature_index": feature_index,
                                "feature": feature,
                                "reported_value": reported,
                                "was_missing_before_imputation": was_missing.astype(int),
                                "feature_value_standardized": x_explain[:, feature_index],
                                "feature_value_model_input": transformed_values[:, feature_index],
                                "feature_value_display": display_values[:, feature_index],
                                "shap_standardized_log1p": shap_values[:, feature_index],
                                "shap_log1p": shap_log1p[:, feature_index],
                            }
                        )
                        feature_frame["abs_shap_log1p"] = feature_frame[
                            "shap_log1p"
                        ].abs()
                        long_rows.append(feature_frame)

                    audit_rows.append(
                        {
                            "model": model_name,
                            "profile": profile_name,
                            "cohort": profile.cohort,
                            OUTER_FOLD: outer_fold,
                            "train_rows": len(train),
                            "train_papers": int(train[PAPER].nunique()),
                            "test_rows": len(test),
                            "test_papers": int(test[PAPER].nunique()),
                            "explained_rows": len(test_explain),
                            "model_seed": model_seed,
                            "prediction_max_abs_diff": prediction_max_abs_diff,
                            "additivity_max_abs_error_standardized": additivity_max_abs_error,
                            "target_scaler_mean_log1p": y_mean,
                            "target_scaler_scale_log1p": y_scale,
                            "explainer": method,
                            "feature_order": json.dumps(list(profile.features)),
                        }
                    )
    except Exception as exc:
        manifest["failure"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "timestamp": datetime.now().astimezone().isoformat(),
        }
        manifest["finished_at"] = datetime.now().astimezone().isoformat()
        _atomic_json(output / "run_manifest.json", manifest)
        raise

    long_values = pd.concat(long_rows, ignore_index=True)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    audit = pd.DataFrame(audit_rows)
    if len(predictions) != expected_explained_model_profile_rows:
        raise AssertionError(
            "Explained row count does not match the requested fold/profile/model scope: "
            f"got {len(predictions)}, expected {expected_explained_model_profile_rows}."
        )
    global_importance = _global_importance(long_values)
    fold_importance = _fold_importance(long_values)
    _atomic_csv(output / "oof_shap_values_long.csv", long_values)
    _atomic_csv(output / "oof_shap_predictions.csv", predictions)
    _atomic_csv(output / "fold_audit.csv", audit)
    _atomic_csv(output / "fold_importance.csv", fold_importance)
    _atomic_csv(output / "global_importance.csv", global_importance)
    manifest["completed"] = True
    manifest["finished_at"] = datetime.now().astimezone().isoformat()
    manifest["explained_records"] = int(predictions[RECORD].nunique())
    manifest["explained_model_profile_rows"] = len(predictions)
    manifest["long_shap_rows"] = len(long_values)
    manifest["maximum_refit_prediction_abs_diff"] = float(
        audit["prediction_max_abs_diff"].max()
    )
    manifest["maximum_shap_additivity_abs_error_standardized"] = float(
        audit["additivity_max_abs_error_standardized"].max()
    )
    manifest["artifacts"] = [
        "fold_audit.csv",
        "fold_importance.csv",
        "global_importance.csv",
        "oof_shap_predictions.csv",
        "oof_shap_values_long.csv",
        "run_manifest.json",
    ]
    _atomic_json(output / "run_manifest.json", manifest)
    _atomic_json(
        output / "completion.json",
        {
            "completed": True,
            "source_run": _portable_path(run_dir),
            "output": _portable_path(output),
            "models": models,
            "profiles": profiles,
            "outer_folds": folds,
            "full_oof_coverage": full_oof_coverage,
            "explained_model_profile_rows": len(predictions),
        },
    )
    print(f"[DONE] Grouped SHAP artifacts => {output}", flush=True)
    return output


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Refit frozen paired-chemistry outer folds and compute SHAP only on "
            "held-out articles."
        )
    )
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--source", default=None)
    parser.add_argument("--fold-registry", default=None)
    parser.add_argument("--output-dir", default=None)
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
        default=",".join(DEFAULT_PROFILES),
        help="Comma-separated paired-run profiles (default: core8_ind,complete8).",
    )
    parser.add_argument(
        "--outer-folds",
        default="all",
        help="Comma-separated outer folds or all (default: all).",
    )
    parser.add_argument(
        "--background-rows",
        type=int,
        default=50,
        help=(
            "Training-only background rows for ANN/SVM/ElasticNet explainers "
            "(default: 50)."
        ),
    )
    parser.add_argument(
        "--kernel-nsamples",
        type=int,
        default=200,
        help="Kernel SHAP samples per SVM test row (default: 200).",
    )
    parser.add_argument(
        "--max-test-rows-per-fold",
        type=int,
        default=0,
        help="Paper-balanced test-row cap for smoke tests; 0 explains every row.",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prediction-atol", type=float, default=1e-8)
    parser.add_argument("--additivity-atol", type=float, default=2e-5)
    parser.add_argument("--allow-data-drift", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.background_rows < 1:
        parser.error("--background-rows must be positive.")
    if args.kernel_nsamples < 1:
        parser.error("--kernel-nsamples must be positive.")
    if args.max_test_rows_per_fold < 0:
        parser.error("--max-test-rows-per-fold must be nonnegative.")
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.prediction_atol <= 0 or args.additivity_atol <= 0:
        parser.error("--prediction-atol and --additivity-atol must be positive.")
    try:
        run(args)
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
