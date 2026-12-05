"""The single entry point that builds the feature preprocessor.

Holds :func:`build_preprocessor`: the ``ColumnTransformer`` with optional
winsorization, imputation and the selected encoding for categorical columns
and winsorization (optional) plus imputation and scaling for numerical
columns. The numerical pipeline order is fixed:
``[Winsorizer] -> SimpleImputer -> [scaler]`` — the winsorization comes
strictly before the imputer so that the imputed value is not biased by the
extreme values and the missing-value indicator columns are not clipped. It is
used both in HPO (``tuner.optimize``) and in final training
(``trainer.ModelTrainer``). It builds on the outliers transformer, the
encoders, the column selector and the scalers; no other preprocessing module
may import it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import ValidationError
from sklearn.base import TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    RobustScaler,
    StandardScaler,
)

from configurable_automl_engine.common.definitions import EncodingStrategy
from configurable_automl_engine.preprocessing.columns import ColumnNameSelector
from configurable_automl_engine.preprocessing.encoders import (
    _VALID_ENCODING_STRATEGIES,
    SplitCategoricalEncoder,
    _to_string_array,
)
from configurable_automl_engine.preprocessing.outliers import Winsorizer
from configurable_automl_engine.preprocessing.quantile import (
    _FoldSafeQuantileTransformer,
)
from configurable_automl_engine.preprocessing_presets import (
    ImputationStrategy,
    NoScaling,
    ObjectScalingSpec,
    OutlierSpec,
    QuantileScaling,
    RobustScaling,
    ScalingSpec,
    StandardScaling,
    coerce_outliers,
    coerce_scaling,
)

logger = logging.getLogger(__name__)

#: Module-level default of the ``scaling`` argument: a singleton spec
#: instance. The spec models are frozen (``ConfigDict(frozen=True)``), so the
#: shared default cannot be mutated by a caller.
_DEFAULT_SCALING = StandardScaling()


@dataclass(frozen=True)
class ColumnGroups:
    """The feature columns grouped by the role they play in the pipeline.

    Attributes:
        feature_names: Full list of feature names in column order.
        categorical_features: Names of the columns encoded with the selected
            categorical strategy.
        numerical_features: Names of the columns subject to winsorization,
            imputation and scaling.
    """

    feature_names: Sequence[str]
    categorical_features: Sequence[str] = ()
    numerical_features: Sequence[str] = ()


@dataclass(frozen=True)
class EncodingPlan:
    """The categorical encoding choice and its reproducibility seed.

    Attributes:
        encoding: Categorical encoding strategy (``'one_hot'``,
            ``'ordinal'``, ``'target'``, ``'frequency'`` or ``'hashing'``).
        random_state: Seed for the deterministic hashing encoding.
    """

    encoding: EncodingStrategy = "one_hot"
    random_state: int | None = 42


@dataclass(frozen=True)
class HighCardinalityPlan:
    """The automatic high-cardinality split of the categorical block.

    Attributes:
        threshold: Cardinality threshold (``>= 0``); ``None`` disables the
            automatic mode. Must be set together with ``encoding``.
        encoding: Encoding strategy for the high-cardinality columns; ``None``
            disables the automatic mode.
        hashing_n_components: Number of binary columns per categorical column
            for ``encoding='hashing'`` (``>= 1``).
    """

    threshold: int | None = None
    encoding: EncodingStrategy | None = None
    hashing_n_components: int = 16


@dataclass(frozen=True)
class TargetEncodingSettings:
    """The smoothing parameters of the target encoding.

    Attributes:
        smoothing: Smoothing parameter (``>= 0``); with ``m=0`` the pure
            per-category mean is used.
        fallback: Fallback value for unknown categories; ``None`` uses the
            global mean of the target variable.
    """

    smoothing: float = 20.0
    fallback: float | None = None


@dataclass(frozen=True)
class OutputSettings:
    """The shape of the preprocessed matrix.

    Attributes:
        force_dense_output: Return a dense matrix instead of a sparse one.
        add_indicator: Add binary missing-value indicators for the numerical
            features.
    """

    force_dense_output: bool = False
    add_indicator: bool = True


@dataclass(frozen=True)
class OutlierPlan:
    """The outlier-handling configuration of the numerical block.

    Attributes:
        outliers: Outlier-handling spec: ``None`` (no step), a string
            shorthand (``'none'``/``'quantile'``/``'iqr'``) or an
            ``OutlierSpec`` object.
        algorithm: Algorithm name used only to prefix the WARNING about
            collapsed columns; ``None`` leaves the message unprefixed.
        winsorizer_exclude: Names of the numerical columns that are never
            clipped even when the winsorizer is enabled.
    """

    outliers: OutlierSpec | None = None
    algorithm: str | None = None
    winsorizer_exclude: Sequence[str] | None = None


#: Module-level defaults of the grouped arguments. The dataclasses are frozen,
#: so a shared default cannot be mutated by a caller. Function-call defaults
#: are avoided because ``ruff`` flags them (B008).
_DEFAULT_ENCODING = EncodingPlan()
_DEFAULT_HIGH_CARDINALITY = HighCardinalityPlan()
_DEFAULT_TARGET_ENCODING = TargetEncodingSettings()
_DEFAULT_OUTPUT = OutputSettings()
_DEFAULT_OUTLIERS = OutlierPlan()


def build_preprocessor(
    columns: ColumnGroups,
    encoding: EncodingPlan = _DEFAULT_ENCODING,
    high_cardinality: HighCardinalityPlan = _DEFAULT_HIGH_CARDINALITY,
    target_encoding: TargetEncodingSettings = _DEFAULT_TARGET_ENCODING,
    output: OutputSettings = _DEFAULT_OUTPUT,
    outliers: OutlierPlan = _DEFAULT_OUTLIERS,
    imputation_strategy: ImputationStrategy = "mean",
    scaling: ScalingSpec = _DEFAULT_SCALING,
) -> ColumnTransformer:
    """Build a ColumnTransformer for separate processing of data types.

    Supported categorical strategies (details in API_REFERENCE.md,
    "Categorical encoding"): ``'one_hot'`` (default, sparse one-hot),
    ``'ordinal'``, ``'target'``, ``'frequency'``, ``'hashing'``. With a
    high-cardinality plan that sets both ``threshold`` and ``encoding``,
    columns above the cardinality threshold are encoded with the
    high-cardinality strategy and the rest with ``encoding.encoding``; the
    split is computed from the training data inside
    :class:`SplitCategoricalEncoder`.

    Leakage guards: target/frequency statistics are computed only from the
    training part (on each CV fold the preprocessor is refitted), and target
    encoding in ``fit_transform`` is cross-fitted — each training row is
    encoded with means that exclude the row itself.

    Numerical features are winsorized (``outliers``), imputed
    (``imputation_strategy``) and scaled (``scaling``) per the adaptive
    preprocessing preset; binary missing-value indicators are added when
    ``output.add_indicator`` is set (the default) so the model can tell apart
    a measured value from an imputed one. The winsorization step comes
    strictly BEFORE the imputer: otherwise the mean/median imputation would
    see the extreme values and the 0/1 missing-value indicator columns would
    get clipped. With the default ``outliers=None`` (``method='none'``) the
    step is absent from the pipeline. Indicators are created only for
    features that had missing values on train, so the output width depends on
    the data.

    Columns are selected by name (:class:`ColumnNameSelector`): the column
    order in ``fit``/``transform`` does not matter; missing/duplicated
    columns raise an explicit error. ``np.ndarray`` inputs use a positional
    fallback in the training order of ``columns.feature_names``. With
    ``encoding='ordinal'`` the integer codes are NOT scaled — for linear
    models the incomparable scale of high-cardinality codes can dominate the
    numerical features.

    Args:
        columns: The feature columns grouped by role (full name list,
            categorical and numerical blocks).
        encoding: The categorical encoding choice and its hashing seed.
        high_cardinality: The automatic high-cardinality split of the
            categorical block.
        target_encoding: The smoothing parameters of the target encoding.
        output: The shape of the preprocessed matrix (dense output and
            missing-value indicators).
        outliers: The outlier-handling configuration of the numerical block.
        imputation_strategy: ``'mean'`` (default) or ``'median'`` (robust to
            outliers). Imputation is performed with the configured missing
            indicators.
        scaling: The scaler configuration: a string shorthand (``'standard'``
            (default), ``'robust'``, ``'quantile'`` or ``'none'``) or a
            :class:`~configurable_automl_engine.preprocessing_presets.ScalingSpec`
            object. The shorthand is normalized to its object form;
            validation happens through the model.

    Returns:
        A ``ColumnTransformer`` that converts the input DataFrame into a numerical
        matrix ready to be fed to the model. If no column matched, a
        passthrough transformer is returned.

    Raises:
        ValueError: If a column name from ``columns.categorical_features``/
            ``columns.numerical_features`` is missing in
            ``columns.feature_names``, or an invalid encoding/imputation/
            scaling/outlier configuration is passed, the high-cardinality
            parameters are inconsistent, or the hashing/target-encoding
            parameters are invalid.
    """
    feature_names = list(columns.feature_names)
    categorical_features = list(columns.categorical_features)
    numerical_features = list(columns.numerical_features)

    _validate_encoding_options(encoding, high_cardinality, target_encoding)
    _validate_imputation_strategy(imputation_strategy)

    scaling_spec = _resolve_scaling_spec(scaling)
    # Validation of the outlier spec happens through the model (method
    # discriminator, quantile bounds, extra='forbid'); the string shorthand
    # is normalized to its object form here. None/'none' — no step at all.
    exclude_names = _validate_winsorizer_exclude(
        outliers.winsorizer_exclude, feature_names, numerical_features
    )
    winsorizer = _build_winsorizer(outliers.outliers, outliers.algorithm, exclude_names)

    _validate_feature_names(feature_names, categorical_features, numerical_features)

    if not categorical_features and not numerical_features:
        logger.warning(
            "No features matched for preprocessing. Defaulting to passthrough."
        )
        return _passthrough_transformer(output.force_dense_output)

    transformers: list[tuple[str, TransformerMixin, ColumnNameSelector]] = []
    if categorical_features:
        # Name-based selector: for pd.DataFrame the columns are selected by
        # name on each fit/transform (column order does not matter); for
        # inputs without names (np.ndarray), a positional fallback by
        # training order is used. The selector is picklable, so
        # trainer.save()/pickle work.
        cat_selector = ColumnNameSelector(feature_names, list(categorical_features))
        transformers.append(
            (
                "cat",
                _build_categorical_pipeline(
                    encoding, high_cardinality, target_encoding
                ),
                cat_selector,
            )
        )
    if numerical_features:
        num_selector = ColumnNameSelector(feature_names, list(numerical_features))
        transformers.append(
            (
                "num",
                _build_numerical_pipeline(
                    winsorizer=winsorizer,
                    imputation_strategy=imputation_strategy,
                    scaling_spec=scaling_spec,
                    random_state=encoding.random_state,
                    add_indicator=output.add_indicator,
                ),
                num_selector,
            )
        )

    return _build_column_transformer(transformers, output.force_dense_output)


def _validate_encoding_options(
    encoding: EncodingPlan,
    high_cardinality: HighCardinalityPlan,
    target_encoding: TargetEncodingSettings,
) -> None:
    """Validate the categorical encoding options.

    Args:
        encoding: The categorical encoding choice.
        high_cardinality: The automatic high-cardinality split.
        target_encoding: The target-encoding smoothing settings.

    Raises:
        ValueError: If any encoding option is invalid or inconsistent.
    """
    if encoding.encoding not in _VALID_ENCODING_STRATEGIES:
        raise ValueError(
            f"Unknown encoding strategy: {encoding.encoding!r}. "
            f"Expected one of {_VALID_ENCODING_STRATEGIES}."
        )
    if (
        high_cardinality.encoding is not None
        and high_cardinality.encoding not in _VALID_ENCODING_STRATEGIES
    ):
        raise ValueError(
            f"Unknown high_cardinality_encoding: {high_cardinality.encoding!r}. "
            f"Expected one of {_VALID_ENCODING_STRATEGIES}."
        )
    if (high_cardinality.threshold is None) != (high_cardinality.encoding is None):
        raise ValueError(
            "high_cardinality_threshold and high_cardinality_encoding must be "
            "set together (both provided or both None)."
        )
    if high_cardinality.threshold is not None and high_cardinality.threshold < 0:
        raise ValueError(
            f"high_cardinality_threshold must be >= 0, got "
            f"{high_cardinality.threshold}."
        )
    if high_cardinality.hashing_n_components < 1:
        raise ValueError(
            "hashing_n_components must be >= 1, got "
            f"{high_cardinality.hashing_n_components}."
        )
    if target_encoding.smoothing < 0:
        raise ValueError(
            f"target_encoding_smoothing must be >= 0, got {target_encoding.smoothing}."
        )


def _validate_imputation_strategy(imputation_strategy: ImputationStrategy) -> None:
    """Validate the numerical imputation strategy.

    Args:
        imputation_strategy: The configured imputation strategy.

    Raises:
        ValueError: If the strategy is neither ``'mean'`` nor ``'median'``.
    """
    if imputation_strategy not in ("mean", "median"):
        raise ValueError(
            f"Unknown imputation strategy: {imputation_strategy!r}. "
            "Expected one of ('mean', 'median')."
        )


def _resolve_scaling_spec(scaling: ScalingSpec) -> ObjectScalingSpec:
    """Normalize and validate the scaling spec.

    Validation happens through the model (type discriminator,
    ``quantile_range`` bounds, ``extra='forbid'``); the string shorthand is
    normalized to its object form here.

    Args:
        scaling: A string shorthand or a scaling spec object.

    Returns:
        The validated object form of the scaling specification.

    Raises:
        ValueError: If the scaling spec is invalid.
    """
    try:
        return coerce_scaling(scaling)
    except ValidationError as err:
        raise ValueError(f"Unknown scaling spec: {scaling!r}. {err}") from err


def _validate_feature_names(
    feature_names: list[str],
    categorical_features: list[str],
    numerical_features: list[str],
) -> None:
    """Validate that all requested column names are present in the dataset.

    Args:
        feature_names: Full list of feature names in column order.
        categorical_features: Names of the categorical columns.
        numerical_features: Names of the numerical columns.

    Raises:
        ValueError: If a requested name is missing from ``feature_names``.
    """
    specified_features = list(categorical_features) + list(numerical_features)
    missing_features = [col for col in specified_features if col not in feature_names]
    if missing_features:
        raise ValueError(
            f"Unknown feature name(s): {missing_features}. "
            f"Expected columns: {feature_names}."
        )


def _build_categorical_pipeline(
    encoding: EncodingPlan,
    high_cardinality: HighCardinalityPlan,
    target_encoding: TargetEncodingSettings,
) -> Pipeline:
    """Build the categorical preprocessing stage.

    Args:
        encoding: The categorical encoding choice and its hashing seed.
        high_cardinality: The automatic high-cardinality split.
        target_encoding: The target-encoding smoothing settings.

    Returns:
        The pipeline that converts categorical columns to an encoded matrix.
    """
    return Pipeline(
        steps=[
            # Convert categorical columns to a string object array. This makes the
            # pipeline robust to bool columns: SimpleImputer with
            # strategy="most_frequent" fails on numpy-bool ("SimpleImputer does
            # not support data with dtype bool"), so bool features are converted
            # to strings ("True"/"False") and encoded as regular categories.
            # Missing values (NaN/None) are preserved by _to_string_array, so the
            # imputer below actually fills them (instead of treating "nan"/"None"
            # as distinct unknown categories). feature_names_out="one-to-one"
            # registers get_feature_names_out on this step, so the preprocessor's
            # get_feature_names_out works.
            (
                "to_string",
                FunctionTransformer(_to_string_array, feature_names_out="one-to-one"),
            ),
            # keep_empty_features=True: a fully-missing categorical column would
            # otherwise be dropped by SimpleImputer (an empty feature), the
            # pipeline would then stop matching the preprocessor's get_feature_names_out
            # and the encoder dimensionality.
            (
                "imputer",
                SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            ),
            (
                "encoder",
                SplitCategoricalEncoder(
                    encoding=encoding.encoding,
                    high_cardinality_threshold=high_cardinality.threshold,
                    high_cardinality_encoding=high_cardinality.encoding,
                    hashing_n_components=high_cardinality.hashing_n_components,
                    target_encoding_smoothing=target_encoding.smoothing,
                    target_encoding_fallback=target_encoding.fallback,
                    random_state=encoding.random_state,
                ),
            ),
        ]
    )


def _build_numerical_pipeline(
    winsorizer: Winsorizer | None,
    imputation_strategy: ImputationStrategy,
    scaling_spec: ObjectScalingSpec,
    random_state: int | None,
    add_indicator: bool,
) -> Pipeline:
    """Build the numerical preprocessing stage.

    The pipeline order is ``[winsorizer] -> imputer -> [scaler]``. The
    winsorizer (when enabled) comes strictly BEFORE the imputer: the
    clipping bounds must be learned from the raw training column, otherwise
    the mean imputation sees the outliers and the 0/1 indicator columns get
    clipped.

    Args:
        winsorizer: The configured winsorizer or ``None`` when disabled.
        imputation_strategy: ``'mean'`` or ``'median'`` imputation.
        scaling_spec: The validated scaling specification.
        random_state: Seed forwarded to the quantile transformer.
        add_indicator: Whether to add binary missing-value indicators.

    Returns:
        The pipeline that winsorizes, imputes and scales numerical columns.
    """
    num_steps: list[tuple[str, TransformerMixin]] = []
    if winsorizer is not None:
        num_steps.append(("winsorizer", winsorizer))
    num_steps.append(
        (
            "imputer",
            SimpleImputer(strategy=imputation_strategy, add_indicator=add_indicator),
        )
    )
    scaler = _build_scaler(scaling_spec, random_state=random_state)
    if scaler is not None:
        num_steps.append(("scaler", scaler))
    return Pipeline(steps=num_steps)


def _passthrough_transformer(force_dense_output: bool) -> ColumnTransformer:
    """Build the transformer used when no features matched.

    Args:
        force_dense_output: Whether to force a dense output matrix.

    Returns:
        A ``ColumnTransformer`` that passes the input through unchanged.
    """
    return ColumnTransformer(
        [("bypass", "passthrough", slice(None))],
        remainder="drop",
        sparse_threshold=0.0 if force_dense_output else 0.3,
    )


def _build_column_transformer(
    transformers: list[tuple[str, TransformerMixin, ColumnNameSelector]],
    force_dense_output: bool,
) -> ColumnTransformer:
    """Assemble the final ``ColumnTransformer``.

    Args:
        transformers: The per-stage ``(name, transformer, selector)`` tuples.
        force_dense_output: Whether to force a dense output matrix.

    Returns:
        The assembled ``ColumnTransformer``.
    """
    return ColumnTransformer(
        transformers=(transformers if transformers else [("pass", "passthrough", [0])]),
        remainder="drop",
        # With force_dense_output we always return a dense matrix: sparse parts
        # (hashing) are converted to ndarray; otherwise the standard
        # sparse_threshold=0.3 applies (csr for any sparse part).
        sparse_threshold=0.0 if force_dense_output else 0.3,
    )


def _build_scaler(
    scaling_spec: ObjectScalingSpec,
    random_state: int | None = None,
) -> RobustScaler | StandardScaler | _FoldSafeQuantileTransformer | None:
    """Build the scaler from a validated scaling spec.

    Args:
        scaling_spec: The object form of a scaling specification
            (the output of :func:`coerce_scaling`).
        random_state: Seed forwarded to the quantile transformer
            (deterministic subsampling); ignored by the other scalers.

    Returns:
        A ``RobustScaler``/``StandardScaler``/``_FoldSafeQuantileTransformer``
        configured from the spec, or ``None`` for a ``NoScaling`` spec (the
        scaling step is omitted).
    """
    if isinstance(scaling_spec, NoScaling):
        return None
    if isinstance(scaling_spec, RobustScaling):
        return RobustScaler(
            quantile_range=scaling_spec.quantile_range,
            with_centering=scaling_spec.with_centering,
        )
    if isinstance(scaling_spec, QuantileScaling):
        return _FoldSafeQuantileTransformer(
            output_distribution=scaling_spec.output_distribution,
            n_quantiles=scaling_spec.n_quantiles,
            subsample=scaling_spec.subsample,
            random_state=random_state,
        )
    # StandardScaling — the only remaining member of the ScalingSpec union.
    return StandardScaler()


def _build_winsorizer(
    outliers: OutlierSpec | None,
    outlier_algorithm: str | None,
    exclude: list[str] | None = None,
) -> Winsorizer | None:
    """Build the winsorizer from an outlier spec, or ``None`` when disabled.

    Args:
        outliers: The outlier-handling configuration: ``None``/``'none'`` —
            no step; otherwise the clipping configuration. The spec is
            validated through the model (method discriminator, quantile
            bounds, ``extra='forbid'``); the string shorthand is normalized
            to its object form.
        outlier_algorithm: The algorithm name for the collapsed-columns
            WARNING prefix.
        exclude: Names of the numerical columns that are never clipped
            (``exclude`` parameter of :class:`Winsorizer`).

    Returns:
        A configured ``Winsorizer`` or ``None`` when outlier handling is off.

    Raises:
        ValueError: If the outlier spec is invalid (delegated to Pydantic
            validation, a ``ValidationError`` subclass).
    """
    if outliers is None:
        return None
    try:
        outliers_spec = coerce_outliers(outliers)
    except ValidationError as err:
        raise ValueError(f"Unknown outliers spec: {outliers!r}. {err}") from err
    if outliers_spec.method == "none":
        return None
    return Winsorizer(
        method=outliers_spec.method,
        lower_quantile=getattr(outliers_spec, "lower_quantile", 0.01),
        upper_quantile=getattr(outliers_spec, "upper_quantile", 0.99),
        iqr_multiplier=getattr(outliers_spec, "iqr_multiplier", 1.5),
        algorithm_name=outlier_algorithm,
        exclude=exclude,
    )


def _validate_winsorizer_exclude(
    winsorizer_exclude: Sequence[str] | None,
    feature_names: list[str],
    numerical_features: list[str],
) -> list[str] | None:
    """Validate the excluded-column names and log the exclusion.

    The winsorizer step only ever sees the numerical block, so the check
    runs against ``numerical_features``:

    * a name outside ``numerical_features`` is dropped with a DEBUG line —
      it also covers datetime-derived component columns that were already
      removed from the feature set as uninformative (e.g. a constant
      ``<ts>_year`` on the sample), so a stale expansion entry is harmless;
    * a numerical name missing from ``feature_names`` raises — the name
      would never be seen by the preprocessor (a caller-side error).

    Args:
        winsorizer_exclude: The requested excluded column names.
        feature_names: The full feature names in training order.
        numerical_features: The numerical columns.

    Returns:
        The validated list of excluded numerical names (``None`` when
        nothing is excluded), in the order of the input.

    Raises:
        ValueError: If a numerical requested name is missing from
            ``feature_names``.
    """
    if not winsorizer_exclude:
        return None
    exclude: list[str] = []
    for name in winsorizer_exclude:
        if name not in numerical_features:
            logger.debug(
                "winsorizer_exclude: column %r is not a numerical feature "
                "(already dropped or categorical) and cannot be excluded "
                "from winsorization; the entry is ignored.",
                name,
            )
            continue
        if name not in feature_names:
            raise ValueError(
                f"Unknown winsorizer_exclude column: {name!r}. "
                f"Expected columns: {feature_names}."
            )
        exclude.append(name)
    if not exclude:
        return None
    logger.info(
        "Winsorizer excludes %d datetime-derived (or explicitly excluded) "
        "numerical column(s) from clipping: %s",
        len(exclude),
        ", ".join(exclude),
    )
    return exclude
