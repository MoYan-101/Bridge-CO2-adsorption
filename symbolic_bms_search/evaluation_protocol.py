"""Shared publication metrics for paper-grouped CO2 adsorption analyses."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def paper_balanced_weights(groups: pd.Series) -> np.ndarray:
    """Give every paper total weight one, normalized to mean row weight one."""

    normalized = groups.astype(str)
    counts = normalized.value_counts()
    weights = normalized.map(lambda value: 1.0 / counts[value]).to_numpy(dtype=float)
    return weights * len(weights) / weights.sum()


def regression_metrics(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> dict[str, float]:
    y = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "median_ae": float(np.median(np.abs(y - p))),
        "r2": float(r2_score(y, p)) if len(y) >= 2 else np.nan,
    }


def paper_macro_metrics(
    observed: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
) -> dict[str, float]:
    frame = pd.DataFrame(
        {
            "observed": np.asarray(observed, dtype=float),
            "predicted": np.asarray(predicted, dtype=float),
            "paper": pd.Series(groups).astype(str).to_numpy(),
        }
    )
    by_paper = []
    for _, subset in frame.groupby("paper", sort=False):
        metrics = regression_metrics(subset["observed"], subset["predicted"])
        by_paper.append(
            {
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "median_ae": metrics["median_ae"],
            }
        )
    result = pd.DataFrame(by_paper)
    return {f"paper_macro_{col}": float(result[col].mean()) for col in result.columns}


def cluster_bootstrap_statistic(
    frame: pd.DataFrame,
    group_col: str,
    statistic: Callable[[pd.DataFrame], float],
    replicates: int = 2000,
    seed: int = 20260710,
) -> dict[str, float]:
    """Bootstrap independent papers and return a percentile interval."""

    groups = frame[group_col].dropna().astype(str).unique()
    if len(groups) < 2:
        return {"estimate": float(statistic(frame)), "ci_low": np.nan, "ci_high": np.nan}
    group_frames = {
        group: frame.loc[frame[group_col].astype(str).eq(group)].copy()
        for group in groups
    }
    estimate = float(statistic(frame))
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(replicates):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        sample = pd.concat(
            [group_frames[group].assign(_bootstrap_paper=index) for index, group in enumerate(sampled)],
            ignore_index=True,
        )
        values.append(float(statistic(sample)))
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
    }


def paired_paper_error_delta(
    predictions: pd.DataFrame,
    observed_col: str,
    prediction_a_col: str,
    prediction_b_col: str,
    paper_col: str,
    replicates: int = 2000,
    seed: int = 20260710,
) -> dict[str, float]:
    """Return paper-macro RMSE(A)-RMSE(B) and a paper bootstrap interval."""

    def statistic(frame: pd.DataFrame) -> float:
        deltas: list[float] = []
        bootstrap_group = "_bootstrap_paper" if "_bootstrap_paper" in frame else paper_col
        for _, subset in frame.groupby(bootstrap_group, sort=False):
            y = subset[observed_col].to_numpy(dtype=float)
            rmse_a = float(np.sqrt(np.mean(np.square(y - subset[prediction_a_col]))))
            rmse_b = float(np.sqrt(np.mean(np.square(y - subset[prediction_b_col]))))
            deltas.append(rmse_a - rmse_b)
        return float(np.mean(deltas))

    return cluster_bootstrap_statistic(
        predictions,
        group_col=paper_col,
        statistic=statistic,
        replicates=replicates,
        seed=seed,
    )
