"""Compatibility imports for resting-state EEG preprocessing helpers.

The implementation is split across smaller modules so each file stays easy to
review, while this module preserves the original notebook import path.
"""

from src.eeg_preprocessing_paths import (
    expected_subject_outputs,
    find_rest_vhdrs,
    get_completed_subject_ids,
    subject_id_from_vhdr,
    subject_output_dir,
    subject_preprocessing_complete,
)
from src.eeg_preprocessing_pipeline import (
    make_clean_rest_epochs,
    preprocess_all_rest_subjects,
    preprocess_rest_subject,
)
from src.eeg_preprocessing_qc import (
    make_qc_review_tables,
    parse_saved_list,
    rebuild_rest_preprocessing_qc,
    save_qc_review_tables,
)
from src.eeg_preprocessing_types import (
    Condition,
    DEFAULT_ARTIFACT_THRESHOLDS,
    DEFAULT_PREP_PARAMS,
    REST_CONDITIONS,
    RestPreprocessingResult,
)

__all__ = [
    "Condition",
    "DEFAULT_ARTIFACT_THRESHOLDS",
    "DEFAULT_PREP_PARAMS",
    "REST_CONDITIONS",
    "RestPreprocessingResult",
    "expected_subject_outputs",
    "find_rest_vhdrs",
    "get_completed_subject_ids",
    "make_clean_rest_epochs",
    "make_qc_review_tables",
    "parse_saved_list",
    "preprocess_all_rest_subjects",
    "preprocess_rest_subject",
    "rebuild_rest_preprocessing_qc",
    "save_qc_review_tables",
    "subject_id_from_vhdr",
    "subject_output_dir",
    "subject_preprocessing_complete",
]
