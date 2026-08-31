"""Adapter around a real Bayesian Machine Scientist backend."""

from __future__ import annotations

import importlib
import random
import re
import sys
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning


class MissingBMSDependencyError(RuntimeError):
    """Raised when no real BMS implementation is available in the environment."""


class UnsupportedBMSApiError(RuntimeError):
    """Raised when a BMS module is importable but its API shape is unsupported."""


@dataclass(frozen=True)
class SymbolMapping:
    """Mapping between safe symbolic names and the original feature names."""

    safe_to_original: dict[str, str]
    original_to_safe: dict[str, str]

    @property
    def safe_names(self) -> list[str]:
        """Return the safe symbol order used for modeling."""

        return list(self.safe_to_original.keys())


@dataclass
class CandidateEquation:
    """Normalized candidate equation emitted by the adapter."""

    raw_expression: str
    human_readable_expression: str
    simplified_expression: str | None = None
    used_symbols: list[str] = field(default_factory=list)
    complexity: float | int | None = None
    bic: float | None = None
    sse: float | None = None
    seed: int | None = None
    backend_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchRunMetadata:
    """Paper-style search diagnostics for one BMS seed/run."""

    seed: int
    backend_name: str
    prior_path: str
    burnin_steps: int
    retained_samples: int
    thin: int
    post_burnin_steps: int
    unique_formulas_seen: int
    best_description_length: float | None
    best_bic: float | None
    best_sse: float | None
    best_expression: str | None
    best_canonical_expression: str | None
    best_post_burnin_step: int | None
    description_length_trace: list[dict[str, Any]] = field(default_factory=list)


class BMSAdapter:
    """Detect and call a real BMS backend without silently falling back to other libraries."""

    def __init__(
        self,
        import_candidates: tuple[str, ...],
        source_dir: str | Path | None = None,
        max_candidates_per_run: int | None = None,
        backend_options: dict[str, Any] | None = None,
    ) -> None:
        self.import_candidates = import_candidates
        self.source_dir = Path(source_dir).expanduser().resolve() if source_dir else None
        self.max_candidates_per_run = max_candidates_per_run
        self.backend_options = backend_options or {}
        self._backend = None
        self._backend_name = None

    def detect_backend(self) -> Any:
        """Import and return the configured BMS backend."""

        if self._backend is not None:
            return self._backend

        official_backend = self._detect_official_source_backend()
        if official_backend is not None:
            self._backend = official_backend
            self._backend_name = official_backend["name"]
            return official_backend

        import_errors: list[str] = []
        for module_name in self.import_candidates:
            try:
                module = importlib.import_module(module_name)
            except Exception as exc:  # pragma: no cover - depends on user environment
                import_errors.append(f"{module_name}: {exc}")
                continue
            self._backend = {"kind": "generic_module", "module": module, "name": module_name}
            self._backend_name = module_name
            return self._backend

        source_text = str(self.source_dir) if self.source_dir else "<not configured>"
        attempted = ", ".join(self.import_candidates) or "<none>"
        joined_errors = "; ".join(import_errors) if import_errors else "no importable modules were found"
        raise MissingBMSDependencyError(
            "No real Bayesian Machine Scientist backend is available. "
            f"Tried modules: {attempted}. "
            f"BMS_SOURCE_DIR: {source_text}. "
            f"Import results: {joined_errors}. "
            "Install a real BMS package or point BMS_SOURCE_DIR to a compatible source checkout."
        )

    def run_search(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        feature_names: list[str],
        seed: int,
        max_candidates: int | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[list[CandidateEquation], SymbolMapping, SearchRunMetadata]:
        """Run one BMS search and normalize the returned candidate equations."""

        backend = self.detect_backend()
        mapping = build_symbol_mapping(feature_names)
        safe_X = X_train.loc[:, feature_names].copy()
        safe_X.columns = mapping.safe_names

        if backend["kind"] == "official_machine_scientist_source":
            candidates, search_run = self._run_official_source_search(
                backend=backend,
                X_train=safe_X,
                y_train=y_train.reset_index(drop=True),
                feature_names=mapping.safe_names,
                seed=seed,
                max_candidates=max_candidates or self.max_candidates_per_run,
                progress_callback=progress_callback,
            )
        else:
            raise UnsupportedBMSApiError(
                f"BMS backend '{backend['name']}' is importable but not yet wired into "
                "symbolic_bms_search/bms_adapter.py. Update the adapter for this backend."
            )

        if not candidates:
            raise UnsupportedBMSApiError(
                f"BMS backend '{backend['name']}' returned no candidate equations."
            )
        return candidates, mapping, search_run

    def _detect_official_source_backend(self) -> dict[str, Any] | None:
        """Detect the official machine-scientist source checkout."""

        if self.source_dir is None:
            return None
        if not self.source_dir.exists():
            raise MissingBMSDependencyError(
                f"BMS_SOURCE_DIR was configured but does not exist: {self.source_dir}"
            )

        prior_dir = self.source_dir / "Prior"
        expected_paths = [
            self.source_dir / "mcmc.py",
            self.source_dir / "parallel.py",
            prior_dir / "fit_prior.py",
        ]
        if not all(path.exists() for path in expected_paths):
            return None

        source_str = str(self.source_dir)
        prior_str = str(prior_dir)
        if source_str not in sys.path:
            sys.path.insert(0, source_str)
        if prior_str not in sys.path:
            sys.path.insert(0, prior_str)

        try:
            mcmc_module = importlib.import_module("mcmc")
            parallel_module = importlib.import_module("parallel")
            fit_prior_module = importlib.import_module("fit_prior")
        except Exception as exc:  # pragma: no cover - depends on user environment
            raise MissingBMSDependencyError(
                "Official BMS source checkout was found, but importing it failed. "
                f"Source dir: {self.source_dir}. Error: {exc}"
            ) from exc

        return {
            "kind": "official_machine_scientist_source",
            "name": "official_machine_scientist_source",
            "root": self.source_dir,
            "prior_dir": prior_dir,
            "Tree": mcmc_module.Tree,
            "Parallel": parallel_module.Parallel,
            "read_prior_par": fit_prior_module.read_prior_par,
        }

    def _run_official_source_search(
        self,
        backend: dict[str, Any],
        X_train: pd.DataFrame,
        y_train: pd.Series,
        feature_names: list[str],
        seed: int,
        max_candidates: int | None,
        progress_callback: Callable[[dict[str, Any]], None] | None,
    ) -> tuple[list[CandidateEquation], SearchRunMetadata]:
        """Run the official machine-scientist source backend in a paper-like workflow."""

        n_variables = len(feature_names)
        n_parameters = int(self.backend_options.get("num_parameters") or n_variables)
        prior_path = self._resolve_prior_path(
            prior_dir=backend["prior_dir"],
            n_variables=n_variables,
            n_parameters=n_parameters,
        )
        prior_par = backend["read_prior_par"](str(prior_path))

        temperatures = list(self.backend_options.get("temperatures") or [1.0, 1.04, 1.08])
        max_tree_size = int(self.backend_options.get("max_tree_size", 25))
        burnin = int(self.backend_options.get("burnin", 250))
        samples = int(self.backend_options.get("samples", 250))
        thin = int(self.backend_options.get("thin", 10))
        p_rr = float(self.backend_options.get("p_rr", 0.05))
        p_long = float(self.backend_options.get("p_long", 0.45))
        progress_every = max(1, int(self.backend_options.get("progress_every", 25)))
        operators = self.backend_options.get("operators")
        if operators is not None:
            operators = {str(name): int(arity) for name, arity in dict(operators).items()}
            if not operators:
                raise ValueError("Configured BMS operator set cannot be empty.")
        total_post_burnin_steps = samples * thin

        random.seed(seed)
        np.random.seed(seed)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", OptimizeWarning)
            bms = backend["Parallel"](
                temperatures,
                **({"ops": operators} if operators is not None else {}),
                variables=feature_names,
                parameters=[f"a{i}" for i in range(n_parameters)],
                x=X_train.reset_index(drop=True),
                y=y_train.reset_index(drop=True),
                prior_par=prior_par,
                max_size=max_tree_size,
            )

            _maybe_emit_progress(
                progress_callback,
                {
                    "phase": "burnin_start",
                    "seed": seed,
                    "current_step": 0,
                    "total_steps": burnin,
                    "backend_name": backend["name"],
                    "prior_path": str(prior_path),
                },
            )
            for step in range(1, burnin + 1):
                bms.mcmc_step(verbose=False, p_rr=p_rr, p_long=p_long)
                bms.tree_swap()
                if step == 1 or step % progress_every == 0 or step == burnin:
                    _maybe_emit_progress(
                        progress_callback,
                        {
                            "phase": "burnin",
                            "seed": seed,
                            "current_step": step,
                            "total_steps": burnin,
                            "current_description_length": _safe_number(getattr(bms.t1, "E", None)),
                            "current_bic": _safe_number(getattr(bms.t1, "bic", None)),
                        },
                    )

            best_by_canonical: dict[str, CandidateEquation] = {}
            best_overall_candidate: CandidateEquation | None = None
            best_overall_key = (float("inf"), float("inf"), float("inf"), float("inf"))
            unique_formulas_seen: set[str] = set()
            description_length_trace: list[dict[str, Any]] = []
            post_burnin_step = 0

            _maybe_emit_progress(
                progress_callback,
                {
                    "phase": "post_burnin_start",
                    "seed": seed,
                    "current_step": 0,
                    "total_steps": total_post_burnin_steps,
                },
            )
            for _ in range(samples):
                for _ in range(thin):
                    bms.mcmc_step(verbose=False, p_rr=p_rr, p_long=p_long)
                    bms.tree_swap()
                    post_burnin_step += 1

                    current_tree = bms.t1
                    current_canonical = current_tree.canonical()
                    unique_formulas_seen.add(current_canonical)
                    current_expression = materialize_parameterized_expression(
                        str(current_tree),
                        deepcopy(current_tree.par_values.get("d0", {})),
                    )
                    description_length_trace.append(
                        {
                            "post_burnin_step": post_burnin_step,
                            "description_length": _safe_number(getattr(current_tree, "E", None)),
                            "bic": _safe_number(getattr(current_tree, "bic", None)),
                            "expression": current_expression,
                            "canonical_expression": current_canonical,
                        }
                    )

                    candidate = self._store_tree_candidate(
                        best_by_canonical=best_by_canonical,
                        tree=current_tree,
                        seed=seed,
                        backend_name=backend["name"],
                        prior_path=prior_path,
                        feature_names=feature_names,
                        max_candidates=max_candidates,
                        post_burnin_step=post_burnin_step,
                        selection_origin="canonical_best_post_burnin",
                    )

                    current_key = _candidate_sort_key(candidate)
                    if current_key < best_overall_key:
                        best_overall_key = current_key
                        best_overall_candidate = self._tree_to_candidate(
                            tree=current_tree,
                            seed=seed,
                            backend_name=backend["name"],
                            prior_path=prior_path,
                            feature_names=feature_names,
                            post_burnin_step=post_burnin_step,
                            selection_origin="best_so_far_post_burnin",
                        )

                    if (
                        post_burnin_step == 1
                        or post_burnin_step % progress_every == 0
                        or post_burnin_step == total_post_burnin_steps
                    ):
                        _maybe_emit_progress(
                            progress_callback,
                            {
                                "phase": "post_burnin",
                                "seed": seed,
                                "current_step": post_burnin_step,
                                "total_steps": total_post_burnin_steps,
                                "current_description_length": _safe_number(getattr(current_tree, "E", None)),
                                "current_bic": _safe_number(getattr(current_tree, "bic", None)),
                                "best_description_length": (
                                    _safe_number(best_overall_candidate.metadata.get("description_length"))
                                    if best_overall_candidate is not None
                                    else None
                                ),
                                "best_post_burnin_step": (
                                    best_overall_candidate.metadata.get("post_burnin_step")
                                    if best_overall_candidate is not None
                                    else None
                                ),
                                "unique_formulas_seen": len(unique_formulas_seen),
                            },
                        )

        candidates = sorted(best_by_canonical.values(), key=_candidate_sort_key)
        if max_candidates is not None:
            candidates = candidates[:max_candidates]
        if not candidates:
            raise UnsupportedBMSApiError("Official BMS search produced no post-burnin candidates.")

        if best_overall_candidate is not None:
            best_canonical = best_overall_candidate.metadata.get("canonical_expression")
            for candidate in candidates:
                if candidate.metadata.get("canonical_expression") == best_canonical:
                    candidate.metadata["is_best_so_far_overall"] = True
                    candidate.metadata["selection_origin"] = "best_so_far_post_burnin"
                    candidate.metadata["post_burnin_step"] = best_overall_candidate.metadata.get("post_burnin_step")
                    break

        search_run = SearchRunMetadata(
            seed=seed,
            backend_name=backend["name"],
            prior_path=str(prior_path),
            burnin_steps=burnin,
            retained_samples=samples,
            thin=thin,
            post_burnin_steps=post_burnin_step,
            unique_formulas_seen=len(unique_formulas_seen),
            best_description_length=(
                _safe_number(best_overall_candidate.metadata.get("description_length"))
                if best_overall_candidate is not None
                else None
            ),
            best_bic=best_overall_candidate.bic if best_overall_candidate is not None else None,
            best_sse=best_overall_candidate.sse if best_overall_candidate is not None else None,
            best_expression=best_overall_candidate.raw_expression if best_overall_candidate is not None else None,
            best_canonical_expression=(
                best_overall_candidate.metadata.get("canonical_expression")
                if best_overall_candidate is not None
                else None
            ),
            best_post_burnin_step=(
                best_overall_candidate.metadata.get("post_burnin_step")
                if best_overall_candidate is not None
                else None
            ),
            description_length_trace=description_length_trace,
        )
        _maybe_emit_progress(
            progress_callback,
            {
                "phase": "completed",
                "seed": seed,
                "current_step": total_post_burnin_steps,
                "total_steps": total_post_burnin_steps,
                "best_description_length": search_run.best_description_length,
                "best_bic": search_run.best_bic,
                "best_post_burnin_step": search_run.best_post_burnin_step,
                "unique_formulas_seen": search_run.unique_formulas_seen,
            },
        )
        return candidates, search_run

    def _store_tree_candidate(
        self,
        best_by_canonical: dict[str, CandidateEquation],
        tree: Any,
        seed: int,
        backend_name: str,
        prior_path: Path,
        feature_names: list[str],
        max_candidates: int | None,
        post_burnin_step: int,
        selection_origin: str,
    ) -> CandidateEquation:
        """Insert or update a canonical candidate based on its BMS quality."""

        canonical = tree.canonical()
        candidate = self._tree_to_candidate(
            tree=tree,
            seed=seed,
            backend_name=backend_name,
            prior_path=prior_path,
            feature_names=feature_names,
            post_burnin_step=post_burnin_step,
            selection_origin=selection_origin,
        )
        existing = best_by_canonical.get(canonical)
        if existing is None or _candidate_sort_key(candidate) < _candidate_sort_key(existing):
            best_by_canonical[canonical] = candidate
            stored_candidate = candidate
        else:
            stored_candidate = existing

        if max_candidates is not None and len(best_by_canonical) > max_candidates * 3:
            trimmed = sorted(best_by_canonical.items(), key=lambda item: _candidate_sort_key(item[1]))[
                : max_candidates * 2
            ]
            best_by_canonical.clear()
            best_by_canonical.update(trimmed)

        return best_by_canonical.get(canonical, stored_candidate)

    def _tree_to_candidate(
        self,
        tree: Any,
        seed: int,
        backend_name: str,
        prior_path: Path,
        feature_names: list[str],
        post_burnin_step: int,
        selection_origin: str,
    ) -> CandidateEquation:
        """Convert a sampled BMS tree into a normalized candidate record."""

        expression_template = str(tree)
        parameter_values = deepcopy(tree.par_values.get("d0", {}))
        raw_expression = materialize_parameterized_expression(expression_template, parameter_values)
        backend_tree = deepcopy(tree)
        backend_tree.fit_par = {}
        backend_tree.representative = {}
        backend_tree.x = {"d0": pd.DataFrame()}
        backend_tree.y = {"d0": pd.Series(dtype=float)}
        used_symbols = extract_used_symbols(raw_expression, feature_names)

        return CandidateEquation(
            raw_expression=raw_expression,
            human_readable_expression=raw_expression,
            simplified_expression=None,
            used_symbols=used_symbols,
            complexity=_safe_number(getattr(tree, "size", None)),
            bic=_safe_number(getattr(tree, "bic", None)),
            sse=_safe_number(
                getattr(tree, "sse", {}).get("d0")
                if isinstance(getattr(tree, "sse", None), dict)
                else getattr(tree, "sse", None)
            ),
            seed=seed,
            backend_name=backend_name,
            metadata={
                "canonical_expression": tree.canonical(),
                "description_length": _safe_number(getattr(tree, "E", None)),
                "parameter_values": parameter_values,
                "expression_template": expression_template,
                "prior_path": str(prior_path),
                "backend_tree": backend_tree,
                "feature_names": feature_names,
                "post_burnin_step": post_burnin_step,
                "selection_origin": selection_origin,
                "is_best_so_far_overall": False,
            },
        )

    @staticmethod
    def _resolve_prior_path(prior_dir: Path, n_variables: int, n_parameters: int) -> Path:
        """Resolve the best matching prior parameter file for the official source backend."""

        exact_pattern = f"final_prior_param_sq.named_equations.nv{n_variables}.np{n_parameters}*.dat"
        matches = sorted(prior_dir.glob(exact_pattern))
        if matches:
            return matches[-1]
        raise MissingBMSDependencyError(
            "Official BMS source was found, but no matching prior parameter file exists for "
            f"nv={n_variables}, np={n_parameters} under {prior_dir}. "
            "Either reduce variables/parameters or fit a matching prior upstream."
        )


def build_symbol_mapping(feature_names: list[str]) -> SymbolMapping:
    """Map arbitrary feature names to safe symbolic names x0, x1, ..."""

    safe_to_original = {f"x{idx}": name for idx, name in enumerate(feature_names)}
    original_to_safe = {name: safe for safe, name in safe_to_original.items()}
    return SymbolMapping(safe_to_original=safe_to_original, original_to_safe=original_to_safe)


def extract_used_symbols(expression: str, safe_names: list[str]) -> list[str]:
    """Extract safe symbolic variable names from an expression string."""

    found = []
    for safe_name in safe_names:
        if re.search(rf"\b{re.escape(safe_name)}\b", expression):
            found.append(safe_name)
    return found


def replace_symbols(expression: str, safe_to_original: dict[str, str]) -> str:
    """Replace safe symbols with bracketed original feature names for readability."""

    readable = expression
    for safe_name, original_name in sorted(safe_to_original.items(), key=lambda item: -len(item[0])):
        readable = re.sub(
            rf"\b{re.escape(safe_name)}\b",
            f"[{original_name}]",
            readable,
        )
    return readable


def materialize_parameterized_expression(
    expression_template: str,
    parameter_values: dict[str, Any],
) -> str:
    """Replace BMS parameter placeholders like _a0_ with fitted numeric values."""

    expression = expression_template
    for parameter_name, parameter_value in sorted(parameter_values.items(), key=lambda item: -len(item[0])):
        numeric = _safe_number(parameter_value)
        if numeric is None:
            continue
        replacement = f"({repr(float(numeric))})"
        expression = re.sub(rf"\b{re.escape(parameter_name)}\b", replacement, expression)
    return expression


def _candidate_sort_key(candidate: CandidateEquation) -> tuple[float, ...]:
    """Sort BMS candidates by description length, then BIC, then complexity."""

    description_length = _safe_number(candidate.metadata.get("description_length"))
    return (
        float(description_length) if description_length is not None else float("inf"),
        float(candidate.bic) if candidate.bic is not None else float("inf"),
        float(candidate.complexity) if candidate.complexity is not None else float("inf"),
        float(len(candidate.raw_expression)),
    )


def _safe_number(value: Any) -> float | int | None:
    """Convert numeric-like values to Python numbers when possible."""

    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric.is_integer():
        return int(numeric)
    return numeric


def _maybe_emit_progress(
    progress_callback: Callable[[dict[str, Any]], None] | None,
    payload: dict[str, Any],
) -> None:
    """Send progress events to the caller when a callback is configured."""

    if progress_callback is None:
        return
    progress_callback(payload)
