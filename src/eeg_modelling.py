"""Compatibility imports for EEG modelling utilities."""

from src.eeg_modelling_constants import BASE_METADATA_COLS, ID_COLS
from src.eeg_modelling_data import dataset_summary, make_subject_level_datasets, validate_subject_feature_table
from src.eeg_modelling_nested import evaluate_nested_cv, fit_full_cohort_model
from src.eeg_modelling_interpretation import (
    evaluate_random_forest_feature_combo,
    evaluate_random_forest_feature_combo_with_metrics,
    evaluate_three_view_probability_ensemble,
    random_forest_feature_importances,
)
from src.eeg_modelling_models import (
    evaluate_cv_and_test,
    evaluate_feature_subtypes,
    feature_subtype_columns,
    make_first_attempt_models,
    prepare_xy,
)
from src.eeg_modelling_plots import (
    plot_cv_test_balanced_accuracy,
    plot_feature_subtype_results,
    plot_top_feature_importances,
)

__all__ = [
    "BASE_METADATA_COLS",
    "ID_COLS",
    "dataset_summary",
    "validate_subject_feature_table",
    "evaluate_cv_and_test",
    "evaluate_nested_cv",
    "fit_full_cohort_model",
    "evaluate_feature_subtypes",
    "evaluate_random_forest_feature_combo",
    "evaluate_random_forest_feature_combo_with_metrics",
    "evaluate_three_view_probability_ensemble",
    "feature_subtype_columns",
    "make_first_attempt_models",
    "make_subject_level_datasets",
    "plot_cv_test_balanced_accuracy",
    "plot_feature_subtype_results",
    "plot_top_feature_importances",
    "prepare_xy",
    "random_forest_feature_importances",
]
