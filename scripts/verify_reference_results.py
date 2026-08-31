#!/usr/bin/env python3
"""Recalculate headline metrics from the distributed frozen tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SOURCE_SHA = "c710ca584c217b459697c62ea54dc24872ddcf19d308e89a8c9c447ecbdce070"
EXPECTED_FOLD_SHA = "a2513fc04e4c91f145d0f3493276c8eb9985809a238db905ef604bab75e76a41"
EXPECTED_ANN_RMSE = {
    "lambda_0": 1.6126016342823208,
    "lambda_0p005": 1.6265870469098451,
    "lambda_0p01": 1.6145619236975377,
    "lambda_0p03": 1.6110418128661792,
    "lambda_0p07": 1.5450195916630107,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(actual: float, expected: float, *, atol: float = 1e-9) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=atol):
        raise AssertionError(f"Expected {expected:.12g}, got {actual:.12g}")


def paper_macro_rmse(frame: pd.DataFrame) -> float:
    per_paper = frame.groupby("paper_id", sort=False).apply(
        lambda part: float(np.sqrt(np.mean(np.square(part["predicted"] - part["observed"])))),
        include_groups=False,
    )
    return float(per_paper.mean())


def verify_data() -> None:
    dataset = ROOT / "data/co2_adsorption.csv"
    folds = ROOT / "results/frozen_runs/black_box/folds/article_outer_folds.csv"
    if sha256(dataset) != EXPECTED_SOURCE_SHA:
        raise AssertionError("Paper-analysis dataset hash changed")
    if sha256(folds) != EXPECTED_FOLD_SHA:
        raise AssertionError("Frozen article-fold registry hash changed")

    records = pd.read_csv(dataset)
    required = {
        "record_id",
        "paper_id",
        "sample_id",
        "analysis_tier",
        "Sbet (m2g-1)",
        "Vtotal (cm3g-1)",
        "Vmicro (cm3g-1)",
        "P (bar)",
        "T (K)",
        "C (%)",
        "O (%)",
        "N (%)",
        "Uptake (mmolg-1)",
    }
    missing = sorted(required.difference(records.columns))
    if missing:
        raise AssertionError(f"Dataset is missing required columns: {missing}")
    if records["record_id"].isna().any() or not records["record_id"].is_unique:
        raise AssertionError("record_id must be complete and unique")

    core = records.loc[records["analysis_tier"].eq("homogeneous_core")]
    complete = core.dropna(subset=["C (%)", "O (%)", "N (%)"])
    if (len(records), len(core), core["paper_id"].nunique()) != (1293, 906, 68):
        raise AssertionError("Dataset/core counts changed")
    if (len(complete), complete["paper_id"].nunique()) != (295, 34):
        raise AssertionError("Complete8 counts changed")

    registry = pd.read_csv(folds)
    registry = registry.loc[registry["analysis_tier"].eq("homogeneous_core")]
    if registry["paper_id"].duplicated().any():
        raise AssertionError("A paper occurs in more than one outer fold")
    if set(registry["paper_id"].astype(str)) != set(core["paper_id"].astype(str)):
        raise AssertionError("Outer-fold registry does not cover the homogeneous core")
    if sorted(registry["outer_fold"].astype(int).unique()) != [1, 2, 3, 4, 5]:
        raise AssertionError("Expected five article-disjoint outer folds")


def verify_black_box() -> None:
    root = ROOT / "results/frozen_runs/black_box/complete8"
    for label, expected in EXPECTED_ANN_RMSE.items():
        oof = pd.read_csv(root / label / "oof_predictions.csv")
        ann = oof.loc[oof["model"].eq("ANN") & oof["profile"].eq("complete8")]
        if len(ann) != 295 or ann["record_id"].nunique() != 295:
            raise AssertionError(f"{label}: incomplete ANN OOF coverage")
        close(paper_macro_rmse(ann), expected)

    importance = pd.read_csv(
        ROOT / "results/frozen_runs/black_box/complete8_shap/lambda_0p07/global_importance.csv"
    ).sort_values("rank")
    if importance.head(3)["feature"].tolist() != ["P (bar)", "Sbet (m2g-1)", "T (K)"]:
        raise AssertionError("Final held-out SHAP coordinate ranking changed")
    close(float(importance.head(3)["normalized_paper_macro_share"].sum()), 0.6741520109684505)


def verify_white_box() -> None:
    dcf_root = ROOT / "results/frozen_runs/white_box/dcf_article_held_out"
    predictions = pd.read_csv(dcf_root / "paper_grouped_oof_predictions.csv")
    dcf = predictions.loc[
        predictions["analysis_tier"].eq("homogeneous_core")
        & predictions["model"].eq("dcf_sbet")
    ]
    if len(dcf) != 906 or dcf["paper_id"].nunique() != 68:
        raise AssertionError("DCF OOF coverage changed")
    close(paper_macro_rmse(dcf), 1.3841706907194682)
    residual = dcf["observed"] - dcf["predicted"]
    ss_res = float(np.square(residual).sum())
    ss_tot = float(np.square(dcf["observed"] - dcf["observed"].mean()).sum())
    close(1.0 - ss_res / ss_tot, 0.8312294217355667)

    equation = json.loads((dcf_root / "equation.json").read_text(encoding="utf-8"))
    close(equation["q_ref_mmol_g"], 2.8139320090011335)
    close(equation["alpha_sbet"], 0.24315115976471235)
    close(equation["n_pressure"], 0.5098850666576487)
    close(equation["c_temperature"], 0.9127478021159656)

    bms = pd.read_csv(
        ROOT / "results/reference/bms/bms_dcf_recovery_metrics.csv"
    ).set_index("model")
    if int(bms.loc["bms_strict", "selected_exact_dcf_outer_folds"]) != 5:
        raise AssertionError("Strict-BMS did not recover DCF in 5/5 folds")
    close(bms.loc["bms_strict", "max_abs_difference_vs_dcf_mmol_g"], 0.0)
    close(bms.loc["bms_strict", "article_macro_rmse_mmol_g"], 1.3841706913683496)


def verify_no_forbidden_artifacts() -> None:
    forbidden = {".pdf", ".png", ".svg", ".pptx", ".docx", ".xlsx"}
    found = [
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in forbidden
    ]
    if found:
        raise AssertionError(f"Forbidden non-release artifacts found: {found}")


def verify_checksums() -> None:
    manifest = ROOT / "checksums.sha256"
    if not manifest.is_file():
        raise FileNotFoundError("checksums.sha256 is missing")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative_path = line.split("  ", 1)
        path = ROOT / relative_path
        if sha256(path) != expected:
            raise AssertionError(f"Checksum mismatch: {relative_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Skip repository checksum verification while assembling a release.",
    )
    args = parser.parse_args()
    verify_data()
    verify_black_box()
    verify_white_box()
    verify_no_forbidden_artifacts()
    if not args.skip_checksums:
        verify_checksums()
    print("Reference data and headline numerical results are internally consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
