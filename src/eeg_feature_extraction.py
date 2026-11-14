"""Compatibility imports for resting-state EEG feature extraction helpers.

Feature extraction is organised into focused modules, but this file keeps the
original notebook API stable. Assigning EEG_BANDS, CONNECTIVITY_BANDS, or
REGIONS here updates the shared configuration used by the implementation.
"""

from __future__ import annotations

import sys
import types

import src.eeg_feature_config as _cfg
from src.eeg_feature_batch import (
    compute_complexity_features,
    compute_feature_groups,
    extract_all_features,
    extract_epoch_file_features,
    extract_features_resumable,
    save_features,
)
from src.eeg_feature_connectivity import compute_connectivity_graph_features
from src.eeg_feature_figures import (
    run_microstate_article_pilot,
    save_article_connectivity_matrix_figure,
    save_article_epoch_trace_figure,
    save_article_psd_band_figure,
    save_article_specparam_figure,
)
from src.eeg_feature_spectral import (
    bandpower_from_psd,
    compute_aperiodic_features,
    compute_spectral_features,
    compute_time_domain_features,
)
from src.eeg_feature_tables import (
    available_channels,
    dependency_table,
    feature_family_table,
    find_clean_epoch_files,
    load_epochs,
    make_regions_from_prefixes,
    parse_epoch_path,
    region_channel_table,
    summarize_epoch_files,
)
from src.eeg_microstates import (
    backfit_microstate_features,
    backfit_microstate_features_by_condition,
    fit_microstate_templates,
    fit_microstate_templates_by_condition,
    microstate_note,
)

_CONFIG_NAMES = {
    "EEG_BANDS",
    "CONNECTIVITY_BANDS",
    "REGIONS",
    "PSD_FMIN",
    "PSD_FMAX",
    "WELCH_WINDOW_S",
}


class _FeatureExtractionModule(types.ModuleType):
    def __getattr__(self, name):
        if name in _CONFIG_NAMES:
            return getattr(_cfg, name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name in _CONFIG_NAMES:
            setattr(_cfg, name, value)
        else:
            super().__setattr__(name, value)


sys.modules[__name__].__class__ = _FeatureExtractionModule

__all__ = [
    "CONNECTIVITY_BANDS",
    "EEG_BANDS",
    "PSD_FMAX",
    "PSD_FMIN",
    "REGIONS",
    "WELCH_WINDOW_S",
    "available_channels",
    "backfit_microstate_features",
    "backfit_microstate_features_by_condition",
    "bandpower_from_psd",
    "compute_aperiodic_features",
    "compute_complexity_features",
    "compute_connectivity_graph_features",
    "compute_feature_groups",
    "compute_spectral_features",
    "compute_time_domain_features",
    "dependency_table",
    "extract_all_features",
    "extract_epoch_file_features",
    "extract_features_resumable",
    "feature_family_table",
    "find_clean_epoch_files",
    "fit_microstate_templates",
    "fit_microstate_templates_by_condition",
    "load_epochs",
    "make_regions_from_prefixes",
    "microstate_note",
    "parse_epoch_path",
    "region_channel_table",
    "run_microstate_article_pilot",
    "save_article_connectivity_matrix_figure",
    "save_article_epoch_trace_figure",
    "save_article_psd_band_figure",
    "save_article_specparam_figure",
    "save_features",
    "summarize_epoch_files",
]
