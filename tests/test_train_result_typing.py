"""Static and runtime contracts of the ``train_best_model`` result type."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mypy import api

import configurable_automl_engine as caml
from configurable_automl_engine import TrainResult, train_best_model

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _noisy_df(n_rows: int, seed: int = 0) -> pd.DataFrame:
    """A small regression frame with one informative feature."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame(rng.randn(n_rows, 5), columns=[f"f{i}" for i in range(5)])
    df["target"] = df["f0"] + rng.randn(n_rows) * 2.0
    return df


def _cfg(tmp_path: Path) -> dict[str, object]:
    """A minimal single-algorithm config with a short HPO phase."""
    return {
        "general": {
            "comparison_metric": "r2",
            "validation_strategy": "k_fold",
            "n_folds": 4,
            "path_to_model": str(tmp_path / "model.pkl"),
            "phases": [
                {"name": "search", "n_trials": 2, "action": "all_algorithms"},
                {
                    "name": "final",
                    "n_trials": 1,
                    "action": "select",
                    "strategy": "cv_best",
                    "output": "winner",
                },
            ],
        },
        "algorithms": {
            "ridge": {
                "enable": True,
                "limit_hyperparameters": True,
                "hyperparameters": {"alpha": [0.1, 1.0]},
            }
        },
    }


def test_train_result_is_exported() -> None:
    """The typed result is part of the public package surface."""
    assert caml.TrainResult is TrainResult
    assert "TrainResult" in caml.__all__


def test_train_result_annotations_are_checked_by_mypy(tmp_path: Path) -> None:
    """Mypy reveals concrete key types and rejects an unknown key."""
    snippet = tmp_path / "train_result_snippet.py"
    snippet.write_text(
        textwrap.dedent(
            """
            import pandas as pd

            from configurable_automl_engine import TrainResult, train_best_model


            def _check(df: pd.DataFrame, result: TrainResult) -> None:
                reveal_type(train_best_model({}, df)["algorithm"])
                reveal_type(result["algorithm"])
                reveal_type(result["holdout_score"])
                reveal_type(result["bbc_score"])
                result["does_not_exist"]
            """
        ),
        encoding="utf-8",
    )

    stdout, _stderr, status = api.run(
        [
            "--config-file",
            str(_REPO_ROOT / "pyproject.toml"),
            "--follow-imports=silent",
            "--no-incremental",
            "--no-error-summary",
            str(snippet),
        ]
    )

    assert status != 0
    # Older mypy releases print fully qualified names ("builtins.str"),
    # newer ones use the short spelling ("str").
    assert (
        stdout.count('Revealed type is "str"')
        + stdout.count('Revealed type is "builtins.str"')
        == 2
    )
    assert (
        stdout.count('Revealed type is "float"')
        + stdout.count('Revealed type is "builtins.float"')
        == 2
    )
    assert 'TypedDict "TrainResult" has no key "does_not_exist"' in stdout


@pytest.mark.parametrize(
    ("n_rows", "has_holdout"),
    [(150, True), (60, False)],
    ids=["holdout", "bbc"],
)
def test_train_result_stays_a_json_serializable_dict(
    tmp_path: Path, n_rows: int, has_holdout: bool
) -> None:
    """The result is a plain dict in both the hold-out and BBC-CV modes."""
    result = train_best_model(
        config=_cfg(tmp_path), df=_noisy_df(n_rows), target="target"
    )

    assert isinstance(result, dict)
    assert set(result) >= {
        "algorithm",
        "score",
        "metric",
        "params",
        "model_path",
        "random_state",
    }
    assert isinstance(result["algorithm"], str)
    # No custom encoder: every value must already be JSON-native.
    json.loads(json.dumps(result))

    if has_holdout:
        assert "holdout_score" in result
        assert "bbc_score" not in result
    else:
        assert "holdout_score" not in result
        assert "bbc_score" in result
