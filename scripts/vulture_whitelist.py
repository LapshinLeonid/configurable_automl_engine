"""Vulture whitelist for reviewed false positives.

The CI dead-code check runs
``vulture src scripts/vulture_whitelist.py --min-confidence 60``.
Every entry below is a reviewed finding that must stay in the source tree:
an argument required by a protocol, a public API member, or a framework
hook. Add a short justification next to each new entry.
"""

# --- Arguments dictated by a protocol or framework interface ---------------

filename  # _HandlerFactory protocol: logging handler constructor keyword.
maxBytes  # _HandlerFactory protocol: logging handler constructor keyword.
backupCount  # _HandlerFactory protocol: logging handler constructor keyword.
exc_info  # Context-manager __exit__ protocol: ``*exc_info`` signature.
fit_params  # sklearn fit(X, y, **fit_params) interface, kept for compatibility.
exc_type  # Context-manager __exit__ protocol: required exception type argument.
tb  # Context-manager __exit__ protocol: required traceback argument.

# --- Pydantic / pickle / module protocol hooks ------------------------------

model_config  # Pydantic BaseModel reserved configuration attribute.
_.__setstate__  # Pickle protocol hook for backward-compatible state restore.
_.__getstate__  # Pickle protocol hook for backward-compatible state capture.
__getattr__  # Module-level deprecation alias hook (PEP 562).
_.put_nowait  # _QueueLike protocol surface of a multiprocessing queue.
_.allow_nan  # sklearn estimator tags protocol: input_tags.allow_nan flag.

# --- Public API members (documented, called by users or by tests) -----------

get_logger  # Public logging helper exposed by common.log_setup.
reset_pooled_fallback_warnings  # Public test-support hook for warn-once state.
get_metric  # Public raw-metric lookup helper.
is_greater_better  # Public metric-direction helper.
reset_small_sample_warnings  # Public test-support hook for warn-once state.
_.find_by_label  # Public ExperimentStore query API.
_.list_runs  # Public ExperimentStore summary API.
_.get_last_clip_counts  # Public Winsorizer diagnostics API.
_.ensemble_model  # Public ExperimentFacade API.
_.export  # Public ExperimentFacade API.
_.explain  # Public ExperimentFacade API.
_.from_settings  # Public ModelTrainer constructor from a settings object.

# --- Test-support accessors (read only by the test suite) -------------------

_.segment_names  # Read only by tests/test_parallel_deadlines.py; not a public API.
_.temp_files  # Read only by tests/test_parallel_deadlines.py; not a public API.

# --- TypedDict / dataclass fields and fitted estimator attributes -----------

average_test_size  # ValidationDecision TypedDict key, populated in return dicts.
regime  # ValidationDecision TypedDict key, populated in return dicts.
size_basis  # ComplexityGuardConfig public option and its TypedDict mirror.
_.base_selector_  # sklearn fitted attribute exposed after fit.
_.n_selected_  # sklearn fitted attribute exposed after fit.
_.cardinalities_  # sklearn fitted attribute exposed after fit.
_.resolved_method_  # Public fitted attribute of TargetTransform.
_.preprocessing_preset  # Public ModelTrainer attribute describing the preset.
_.artifact_metadata_  # Public ModelTrainer artifact-provenance attribute.
_.feature_selection_active_  # Public ModelTrainer fitted property.
_.selected_features_mask_  # Public ModelTrainer fitted property.
_.oof_coverage_  # Public ValidationScores property for OOF coverage.
attempts  # Public TaskOutcome field reporting resubmission count.
RANDOM_STATE  # Public package-wide random-state constant.
