"""Statistical regression benchmark: reference distributions and detectors.

The engine is stochastic: the quality of a model depends on the HPO seed, the
order of the folds, the oversampling and the hyperparameter search. A single
point threshold (as in ``tests/test_e2e_pipeline.py``) can miss a systematic
5-10% degradation or, conversely, be flaky. This module provides the building
blocks of a distribution-based regression suite:

* a fixed benchmark set of datasets grouped into algorithm families;
* a reference distribution per family (mean/std/percentiles over a fixed
  seed set) stored in a versioned golden file;
* statistical detectors that flag a significant shift of the mean, an
  inflated dispersion and the appearance of outliers.

Reference file
--------------
The golden distributions live in ``tests/data/statistical_regression_reference
.json`` together with the reference ``version``. The file is regenerated with::

    python -m tests.statistical_benchmark --update

which re-runs every family over :data:`REFERENCE_SEEDS` and rewrites the JSON.
The update is a deliberate, reviewable change: bump :data:`REFERENCE_VERSION`
when the benchmark definition or the reference seeds change, and attach the
rationale to the commit. The comparison tolerances are documented in
:mod:`tests.test_statistical_regression`.

Metric semantics
----------------
Every collected value is converted to the user-facing representation through
``common.metrics.to_user_value`` before it is stored, so the reference is
independent of the scorer sign convention (R2 is "max better", RMSE/MAE are
"min better"). A change of the metric semantics therefore cannot silently
invert the direction of a regression check.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_friedman1, make_regression

from configurable_automl_engine.common.metrics import is_greater_better, to_user_value
from configurable_automl_engine.hpo.default_spaces import DEFAULT_SPACES
from configurable_automl_engine.tuner import optimize
from tests.hpo_spec_factory import make_hpo_request

#: Version of the benchmark definition and of the reference file. Bump it
#: whenever the families, the datasets, the seeds or the collected metrics
#: change, so a stale golden file cannot be compared against a new benchmark.
REFERENCE_VERSION = "1"

#: The fixed seed set of the reference distribution. Six seeds are enough to
#: estimate a mean and a dispersion while keeping the CI budget reasonable
#: (the seed-dependent families are dominated by the tree/forest fits).
REFERENCE_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46, 47)

#: Absolute path of the versioned golden file.
REFERENCE_PATH = (
    Path(__file__).resolve().parent / "data" / "statistical_regression_reference.json"
)

#: Default split size of the hold-out validation used by every family.
_TEST_SIZE = 0.2


def _linear_dataset(n_samples: int) -> Callable[[], tuple[pd.DataFrame, pd.Series]]:
    """Build a factory of a clean linear regression dataset.

    The signal is strong (noise=0.05), so honest linear models reach R2 close
    to 1.0 and the dispersion across seeds is dominated by the HPO/split
    randomness, not by the data.
    """

    def build() -> tuple[pd.DataFrame, pd.Series]:
        X, y = make_regression(
            n_samples=n_samples, n_features=10, noise=0.05, random_state=42
        )
        return pd.DataFrame(X), pd.Series(y, name="target")

    return build


def _friedman_dataset(
    n_samples: int,
) -> Callable[[], tuple[pd.DataFrame, pd.Series]]:
    """Build a factory of a non-linear dataset a tree can exploit."""

    def build() -> tuple[pd.DataFrame, pd.Series]:
        X, y = make_friedman1(n_samples=n_samples, noise=0.1, random_state=42)
        return pd.DataFrame(X), pd.Series(y, name="target")

    return build


def _skewed_positive_dataset(
    n_samples: int,
) -> Callable[[], tuple[pd.DataFrame, pd.Series]]:
    """Build a factory of a strictly positive, skewed target dataset.

    The target is ``exp(y / 5)`` of a clean linear signal: the Gamma GLM
    (log-link, power=1) needs a positive, right-skewed target to converge.
    """

    def build() -> tuple[pd.DataFrame, pd.Series]:
        X, y = make_regression(
            n_samples=n_samples, n_features=10, noise=0.05, random_state=42
        )
        return pd.DataFrame(X), pd.Series(np.exp(y / 5.0), name="target")

    return build


@dataclass(frozen=True)
class Family:
    """A benchmark family: one algorithm on one fixed dataset.

    Attributes:
        name: Unique family identifier (the key of the golden file).
        algo_name: Algorithm passed to :func:`tuner.optimize`.
        metric: Primary metric collected for the family.
        n_trials: Number of HPO trials per seed.
        validation_strategy: Validation strategy of the run.
        n_folds: Fold count (only relevant for the k-fold strategy).
        dataset: Factory returning the fixed ``(X, y)`` pair.
        max_mean_drop: Allowed absolute shift of the mean before the mean
            detector fires (in user-metric units, in the degradation
            direction).
        max_std_ratio: Allowed multiple of the reference standard deviation.
        std_abs_margin: Absolute margin added to the dispersion bound.
        tail_margin: Allowed distance of the extreme value from the reference
            tail percentile before the outlier detector fires.
        notes: Human-readable rationale of the family and its tolerances.
    """

    name: str
    algo_name: str
    metric: str
    n_trials: int
    validation_strategy: str
    n_folds: int
    dataset: Callable[[], tuple[pd.DataFrame, pd.Series]]
    max_mean_drop: float
    max_std_ratio: float
    std_abs_margin: float
    tail_margin: float
    notes: str = ""


#: The benchmark families. The tolerances are deliberately loose on the
#: mean (a 5% absolute drop) and on the dispersion (a 3x multiple plus an
#: absolute floor): the goal is to catch a *systematic* degradation, not the
#: run-to-run noise, and to stay stable across the CI environment (core count,
#: BLAS, library versions).
FAMILIES: tuple[Family, ...] = (
    Family(
        name="linear_ridge",
        algo_name="ridge",
        metric="r2",
        n_trials=6,
        validation_strategy="train_test_split",
        n_folds=5,
        dataset=_linear_dataset(120),
        max_mean_drop=0.05,
        max_std_ratio=3.0,
        std_abs_margin=0.02,
        tail_margin=0.10,
        notes="Scale-sensitive linear family (deterministic-ish baseline).",
    ),
    Family(
        name="linear_elasticnet",
        algo_name="elasticnet",
        metric="r2",
        n_trials=6,
        validation_strategy="train_test_split",
        n_folds=5,
        dataset=_linear_dataset(120),
        max_mean_drop=0.05,
        max_std_ratio=3.0,
        std_abs_margin=0.02,
        tail_margin=0.10,
        notes="Sparse-linear family on clean linear data.",
    ),
    Family(
        name="linear_rmse",
        algo_name="ridge",
        metric="rmse",
        n_trials=6,
        validation_strategy="train_test_split",
        n_folds=5,
        dataset=_linear_dataset(120),
        max_mean_drop=0.05,
        max_std_ratio=3.0,
        std_abs_margin=0.02,
        tail_margin=0.10,
        notes="Minimize-direction control: exercises the to_user_value sign.",
    ),
    Family(
        name="tree_friedman",
        algo_name="decision_tree",
        metric="r2",
        n_trials=8,
        validation_strategy="train_test_split",
        n_folds=5,
        dataset=_friedman_dataset(200),
        max_mean_drop=0.05,
        max_std_ratio=3.0,
        std_abs_margin=0.05,
        tail_margin=0.15,
        notes="High-dispersion tree family on non-linear data.",
    ),
    Family(
        name="forest_linear",
        algo_name="random_forest",
        metric="r2",
        n_trials=6,
        validation_strategy="train_test_split",
        n_folds=5,
        dataset=_linear_dataset(200),
        max_mean_drop=0.05,
        max_std_ratio=3.0,
        std_abs_margin=0.05,
        tail_margin=0.15,
        notes="Bagged-ensemble family with the widest seed scatter.",
    ),
    Family(
        name="glm_gamma",
        algo_name="gammaregressor",
        metric="r2",
        n_trials=3,
        validation_strategy="train_test_split",
        n_folds=5,
        dataset=_skewed_positive_dataset(120),
        max_mean_drop=0.05,
        max_std_ratio=3.0,
        std_abs_margin=0.05,
        tail_margin=0.15,
        notes="GLM family on a skewed, strictly positive target.",
    ),
)

FAMILIES_BY_NAME: dict[str, Family] = {family.name: family for family in FAMILIES}


# --------------------------------------------------------------------------
# Execution of a family
# --------------------------------------------------------------------------


def run_family(family: Family, seeds: tuple[int, ...]) -> list[float]:
    """Run the family over ``seeds`` and return the user-facing scores.

    Each seed fixes the Optuna sampler and the validation split, so the same
    seed reproduces the same score on the same platform. The raw optimizer
    score is converted to the user representation with ``to_user_value``.

    Args:
        family: The benchmark family to run.
        seeds: The fixed seed set.

    Returns:
        list[float]: One user-facing metric value per seed.
    """
    X, y = family.dataset()
    space_overrides = {family.algo_name: deepcopy(DEFAULT_SPACES[family.algo_name])}
    scores: list[float] = []
    for seed in seeds:
        request = make_hpo_request(
            algo_name=family.algo_name,
            n_trials=family.n_trials,
            random_state=seed,
            metric=family.metric,
            validation_strategy=family.validation_strategy,
            n_folds=family.n_folds,
            train_test_split_test_size=_TEST_SIZE,
            space_overrides=space_overrides,
        )
        result = optimize(algo_name=family.algo_name, X=X, y=y, request=request)
        if result is None or result.score is None:
            raise RuntimeError(
                f"family {family.name!r}: optimize() returned no score for seed {seed}"
            )
        scores.append(to_user_value(family.metric, result.score))
    return scores


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def summarize(values: list[float]) -> dict[str, float]:
    """Summarize a distribution with mean/std/min/max and percentiles.

    Args:
        values: The observed metric values.

    Returns:
        dict[str, float]: ``mean``, ``std`` (population), ``min``, ``max``,
            ``p05``, ``p50`` and ``p95``.

    Raises:
        ValueError: If ``values`` is empty.
    """
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("cannot summarize an empty distribution")
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "p05": float(np.percentile(array, 5)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
    }


def _degradation_shift(
    reference: np.ndarray, current: np.ndarray, *, greater_is_better: bool
) -> np.ndarray:
    """Return the elementwise positive-when-worse shift of ``current``.

    For a "max better" metric (R2) the degradation is a drop of the value, so
    the shift is ``reference - current``. For a "min better" metric (RMSE) the
    degradation is a rise, so the shift is ``current - reference``. A negative
    value therefore always means an improvement. The shift is computed
    elementwise so it can be applied to the bootstrap resample vectors.
    """
    if greater_is_better:
        return np.asarray(reference - current, dtype=float)
    return np.asarray(current - reference, dtype=float)


def bootstrap_mean_shift_ci(
    reference: list[float],
    current: list[float],
    *,
    greater_is_better: bool,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 20240101,
) -> tuple[float, float]:
    """Bootstrap the confidence interval of the mean degradation shift.

    The two samples are resampled with replacement independently; the
    percentile interval of the shift (see :func:`_degradation_shift`) is
    returned. A small-sample-safe alternative to a bare t-test: the shift is
    treated as significant only when the whole interval lies above the
    allowed threshold.

    Args:
        reference: The reference distribution.
        current: The freshly measured distribution.
        greater_is_better: Direction of the metric.
        n_resamples: Number of bootstrap resamples.
        confidence: The interval confidence level (e.g. 0.95).
        seed: Seed of the resampling generator (deterministic).

    Returns:
        tuple[float, float]: The lower and upper bounds of the shift interval.

    Raises:
        ValueError: If either sample is empty.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("bootstrap requires non-empty samples")
    rng = np.random.default_rng(seed)
    ref_idx = rng.integers(0, ref.size, size=(n_resamples, ref.size))
    cur_idx = rng.integers(0, cur.size, size=(n_resamples, cur.size))
    ref_means = ref[ref_idx].mean(axis=1)
    cur_means = cur[cur_idx].mean(axis=1)
    shifts = _degradation_shift(
        ref_means, cur_means, greater_is_better=greater_is_better
    )
    alpha = (1.0 - confidence) / 2.0
    lower = float(np.percentile(shifts, 100.0 * alpha))
    upper = float(np.percentile(shifts, 100.0 * (1.0 - alpha)))
    return lower, upper


# --------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RegressionReport:
    """Outcome of the three distribution detectors for one family.

    Attributes:
        family: The family name.
        mean_degraded: The mean dropped significantly beyond the threshold.
        dispersion_degraded: The standard deviation exceeded the bound.
        outlier_detected: The extreme value left the allowed tail band.
        observed: Summary of the current distribution.
        reference: Summary of the reference distribution.
        mean_shift_ci: The bootstrap interval of the mean shift.
    """

    family: str
    mean_degraded: bool
    dispersion_degraded: bool
    outlier_detected: bool
    observed: dict[str, float]
    reference: dict[str, float]
    mean_shift_ci: tuple[float, float]

    @property
    def degraded(self) -> bool:
        """Return whether any detector fired."""
        return self.mean_degraded or self.dispersion_degraded or self.outlier_detected

    def describe(self) -> str:
        """Return a one-line human-readable summary of the report."""
        return (
            f"{self.family}: mean={self.observed['mean']:.4f} "
            f"(ref {self.reference['mean']:.4f}), "
            f"std={self.observed['std']:.4f} "
            f"(ref {self.reference['std']:.4f}), "
            f"shift_ci=({self.mean_shift_ci[0]:.4f}, "
            f"{self.mean_shift_ci[1]:.4f}); "
            f"mean_degraded={self.mean_degraded}, "
            f"dispersion_degraded={self.dispersion_degraded}, "
            f"outlier_detected={self.outlier_detected}"
        )


def detect_regression(
    family: Family,
    current: list[float],
    reference_entry: dict[str, Any],
    *,
    bootstrap_seed: int = 20240101,
) -> RegressionReport:
    """Compare a fresh distribution against the reference with three detectors.

    Detectors:

    * **mean**: the *lower* bound of the bootstrap 95% interval of the
      degradation shift must stay at or below ``family.max_mean_drop`` -- the
      whole interval has to sit above the threshold for the detector to fire,
      so a statistically significant, large enough drop of the mean is
      required. This avoids a flaky t-test on small samples (identical
      distributions never fire, a value exactly on the threshold passes).
    * **dispersion**: the observed standard deviation must not exceed
      ``max_std_ratio * reference_std + std_abs_margin``.
    * **outliers**: the extreme value must stay within ``tail_margin`` of the
      reference tail percentile (the low tail for "max better", the high tail
      for "min better").

    Args:
        family: The benchmark family (supplies the tolerances and direction).
        current: The freshly measured distribution.
        reference_entry: The golden entry of the family (``values`` and the
            stored summary).
        bootstrap_seed: Seed of the bootstrap resampling.

    Returns:
        RegressionReport: The detector outcome.
    """
    greater_is_better = is_greater_better(family.metric)
    reference_values = [float(v) for v in reference_entry["values"]]
    observed = summarize(current)
    reference = summarize(reference_values)

    mean_shift_ci = bootstrap_mean_shift_ci(
        reference_values,
        current,
        greater_is_better=greater_is_better,
        seed=bootstrap_seed,
    )
    mean_degraded = mean_shift_ci[0] > family.max_mean_drop

    dispersion_bound = family.max_std_ratio * reference["std"] + family.std_abs_margin
    dispersion_degraded = observed["std"] > dispersion_bound

    if greater_is_better:
        tail_bound = reference["p05"] - family.tail_margin
        outlier_detected = observed["min"] < tail_bound
    else:
        tail_bound = reference["p95"] + family.tail_margin
        outlier_detected = observed["max"] > tail_bound

    return RegressionReport(
        family=family.name,
        mean_degraded=mean_degraded,
        dispersion_degraded=dispersion_degraded,
        outlier_detected=outlier_detected,
        observed=observed,
        reference=reference,
        mean_shift_ci=mean_shift_ci,
    )


# --------------------------------------------------------------------------
# Golden file
# --------------------------------------------------------------------------


def build_reference() -> dict[str, Any]:
    """Run every family over :data:`REFERENCE_SEEDS` and build the golden dict."""
    families: dict[str, Any] = {}
    for family in FAMILIES:
        values = run_family(family, REFERENCE_SEEDS)
        summary = summarize(values)
        families[family.name] = {
            "algo_name": family.algo_name,
            "metric": family.metric,
            "n_trials": family.n_trials,
            "validation_strategy": family.validation_strategy,
            "n_folds": family.n_folds,
            "notes": family.notes,
            "values": values,
            **summary,
        }
    return {
        "version": REFERENCE_VERSION,
        "seeds": list(REFERENCE_SEEDS),
        "families": families,
    }


def write_reference(path: Path | None = None) -> Path:
    """Build and persist the golden file; return the written path."""
    target = path if path is not None else REFERENCE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(build_reference(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def load_reference(path: Path | None = None) -> dict[str, Any]:
    """Load the golden file and validate its version and family coverage.

    Args:
        path: Optional override of the golden-file path.

    Returns:
        dict[str, Any]: The parsed golden file.

    Raises:
        FileNotFoundError: If the golden file is missing.
        ValueError: If the version does not match :data:`REFERENCE_VERSION` or
            a benchmark family is missing from the file.
    """
    target = path if path is not None else REFERENCE_PATH
    data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    if data.get("version") != REFERENCE_VERSION:
        raise ValueError(
            f"reference version {data.get('version')!r} does not match the "
            f"benchmark version {REFERENCE_VERSION!r}; regenerate the golden "
            "file with `python -m tests.statistical_benchmark --update`"
        )
    missing = [
        family.name for family in FAMILIES if family.name not in data["families"]
    ]
    if missing:
        raise ValueError(f"reference file is missing families: {missing}")
    return data


def _main(argv: list[str] | None = None) -> int:
    """CLI entry point of the reference-file generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update",
        action="store_true",
        help="regenerate the versioned reference file from the benchmark",
    )
    args = parser.parse_args(argv)
    if not args.update:
        parser.print_help()
        return 0
    path = write_reference()
    print(f"wrote reference distribution to {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - manual regeneration entry point
    raise SystemExit(_main())
