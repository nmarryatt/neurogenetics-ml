"""Regression checks for excluding precomputed templates from primary CV."""
import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from src.eeg_modelling_constants import BASE_METADATA_COLS
from src.eeg_modelling_data import make_subject_level_datasets
from src.eeg_modelling_models import evaluate_cv_and_test, evaluate_feature_subtypes


class RecordingClassifier(ClassifierMixin, BaseEstimator):
    fitted_columns = []

    def fit(self, X, y):
        self.fitted_columns.append(tuple(X.columns))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.repeat(self.classes_[0], len(X))


def feature_table():
    rows = []
    for subject in range(8):
        for condition in ('eyes_open', 'eyes_closed'):
            row = dict.fromkeys(BASE_METADATA_COLS, 0)
            row.update(
                subject_id=f'sub-{subject:02}', condition=condition,
                split='train' if subject < 6 else 'test',
                cv_fold=subject // 2 + 1 if subject < 6 else np.nan,
                APOE_group='e4_carrier' if subject % 2 else 'non_e4',
                PICALM_group='AA_AG',
                power_alpha=float(subject), graph_strength=float(subject + 1),
                microstate_A_coverage=float(subject % 2),
            )
            rows.append(row)
    return pd.DataFrame(rows)


class MicrostateExclusionTests(unittest.TestCase):
    def test_defaults_exclude_microstates_from_all_views_without_mutating_input(self):
        original = feature_table()
        before = original.copy(deep=True)
        datasets, columns = make_subject_level_datasets(original)
        for view, frame in datasets.items():
            self.assertFalse(any(c.startswith('microstate_') for c in frame.columns))
            self.assertTrue(columns[view])
            self.assertEqual(frame.subject_id.nunique(), 8)
        self.assertIn('power_alpha_eyes_open', columns['combined'])
        self.assertIn('power_alpha_eyes_closed', columns['combined'])
        pd.testing.assert_frame_equal(original, before)

    def test_explicit_exploratory_opt_in_preserves_precomputed_features(self):
        datasets, columns = make_subject_level_datasets(
            feature_table(), include_precomputed_microstates=True,
        )
        for view in datasets:
            self.assertTrue(any(c.startswith('microstate_') for c in columns[view]))
        self.assertIn('microstate_A_coverage_eyes_closed', columns['combined'])

    def test_primary_full_and_family_fits_never_receive_microstates(self):
        datasets, columns = make_subject_level_datasets(feature_table())
        RecordingClassifier.fitted_columns = []
        models = {'recorder': RecordingClassifier()}
        results, _ = evaluate_cv_and_test(datasets, columns, models)
        families = evaluate_feature_subtypes(datasets, columns, models)
        self.assertEqual(len(results), 3)
        self.assertNotIn('microstate', set(families.feature_subtype))
        self.assertTrue(RecordingClassifier.fitted_columns)
        for fitted_columns in RecordingClassifier.fitted_columns:
            self.assertTrue(fitted_columns)
            self.assertFalse(any(c.startswith('microstate_') for c in fitted_columns))


if __name__ == '__main__':
    unittest.main()
