"""Check the separation of participant-level selection and evaluation."""
import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.eeg_modelling_nested import evaluate_nested_cv, fit_full_cohort_model


class RecordingClassifier(ClassifierMixin, BaseEstimator):
    fits = []

    def fit(self, X, y):
        self.fits.append(set(X.index))
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.tile([0.6, 0.4], (len(X), 1))


def inputs():
    frame = pd.DataFrame({
        'subject_id': [f'sub-{i:02}' for i in range(18)],
        'APOE_group': ['e4_carrier' if i % 2 else 'non_e4' for i in range(18)],
        'power_alpha': np.arange(18, dtype=float),
        # Old partitions intentionally differ from the new evaluation partitions.
        'split': ['train'] * 14 + ['test'] * 4,
    })
    views = {v: frame.copy() for v in ['eyes_open', 'eyes_closed', 'combined']}
    columns = {v: ['power_alpha'] for v in views}
    return views, columns


class NestedCVTests(unittest.TestCase):
    def test_fit_boundaries_and_one_prediction_per_participant(self):
        views, columns = inputs()
        RecordingClassifier.fits = []
        results = evaluate_nested_cv(views, columns, {'recorder': RecordingClassifier()},
                                     n_outer_splits=3, n_inner_splits=2)
        pred = results['predictions']
        self.assertEqual(len(pred), 18)
        self.assertFalse(pred.subject_id.duplicated().any())
        self.assertEqual(set(pred.subject_id), set(views['combined'].subject_id))
        # 3 candidates x 2 inner folds, then one selected outer-training fit.
        self.assertEqual(len(RecordingClassifier.fits), 3 * 7)
        for fold in range(1, 4):
            assignments = results['fold_assignments'].query('outer_fold == @fold')
            outer_test = set(assignments.query("role == 'outer_test'").subject_id)
            outer_train = set(assignments.query("role == 'outer_train'").subject_id)
            calls = RecordingClassifier.fits[(fold - 1) * 7:fold * 7]
            self.assertEqual(calls[-1], outer_train)
            for fit_ids in calls:
                self.assertFalse(fit_ids & outer_test)
            for candidate in range(3):
                for inner in range(1, 3):
                    val = set(assignments.query('inner_validation_fold == @inner').subject_id)
                    self.assertEqual(calls[candidate * 2 + inner - 1], outer_train - val)
        # All scores tie: the documented lexical tie-break is stable.
        self.assertEqual(set(results['selections'].dataset), {'combined'})

    def test_row_order_does_not_change_predictions(self):
        views, columns = inputs()
        expected = evaluate_nested_cv(views, columns, {'recorder': RecordingClassifier()},
                                      n_outer_splits=3, n_inner_splits=2)
        views['eyes_open'] = views['eyes_open'].sample(frac=1, random_state=99)
        actual = evaluate_nested_cv(views, columns, {'recorder': RecordingClassifier()},
                                    n_outer_splits=3, n_inner_splits=2)
        pd.testing.assert_frame_equal(expected['predictions'], actual['predictions'])

    def test_invalid_or_incompatible_inputs_fail(self):
        for change in ['subjects', 'labels', 'duplicate', 'microstates']:
            with self.subTest(change=change):
                views, columns = inputs()
                if change == 'subjects':
                    views['eyes_open'] = views['eyes_open'].iloc[:-1]
                elif change == 'labels':
                    views['eyes_open'].loc[0, 'APOE_group'] = 'unknown'
                elif change == 'duplicate':
                    views['eyes_open'] = pd.concat([views['eyes_open'], views['eyes_open'].iloc[:1]])
                else:
                    views['eyes_open']['microstate_A'] = 0.1
                    columns['eyes_open'].append('microstate_A')
                with self.assertRaises(ValueError):
                    evaluate_nested_cv(views, columns, {'recorder': RecordingClassifier()},
                                       n_outer_splits=3, n_inner_splits=2)

    def test_full_cohort_refit_has_no_final_test_metrics(self):
        views, columns = inputs()
        RecordingClassifier.fits = []
        bundle = fit_full_cohort_model(views, columns, {'recorder': RecordingClassifier()},
                                       n_inner_splits=2)
        self.assertEqual(RecordingClassifier.fits[-1], set(views['combined'].subject_id))
        self.assertEqual(set(bundle['fitting_subject_ids']), set(views['combined'].subject_id))
        self.assertNotIn('summary', bundle)
        self.assertNotIn('test_balanced_accuracy', bundle)

    def test_actual_pipeline_handles_missing_values_inside_cv(self):
        views, columns = inputs()
        for frame in views.values():
            frame.loc[0, 'power_alpha'] = np.nan
        model = Pipeline([('imputer', SimpleImputer(strategy='median')),
                          ('model', LogisticRegression(random_state=7))])
        results = evaluate_nested_cv(views, columns, {'logistic': model},
                                     n_outer_splits=3, n_inner_splits=2)
        self.assertTrue(np.isfinite(results['predictions'].predicted_probability).all())
        self.assertEqual(results['summary'].iloc[0].n_subjects, 18)


if __name__ == '__main__':
    unittest.main()
