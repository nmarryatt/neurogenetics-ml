import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.eeg_feature_selection import LogisticFeatureSelector, prepare_extreme_group_inputs
from src.eeg_modelling_nested import evaluate_nested_cv


class RecordingSelector(LogisticFeatureSelector):
    fits = []

    def fit(self, X, y):
        self.fits.append(set(X.index))
        return super().fit(X, y)


class FeatureSelectionTests(unittest.TestCase):
    def test_ranking_and_holdout_cannot_change_fit(self):
        rng = np.random.default_rng(12)
        y = np.tile([0, 1], 30)
        X = pd.DataFrame({'signal': y * 4 + rng.normal(size=60), 'noise': rng.normal(size=60),
                          'constant': 1., 'missing': np.nan})
        X.loc[0, 'signal'] = np.nan
        selector = LogisticFeatureSelector(1).fit(X, y)
        self.assertEqual(selector.selected_features_, ['signal'])
        original = selector.ranking_.copy()
        selector.transform(X * 1000)
        pd.testing.assert_frame_equal(original, selector.ranking_)
        self.assertEqual(LogisticFeatureSelector('all').fit(X, y).selected_features_, ['signal', 'noise'])
        with self.assertRaises(ValueError):
            selector.transform(X[X.columns[::-1]])

    def test_selector_fits_exclude_inner_and_outer_validation_subjects(self):
        rng = np.random.default_rng(1)
        frame = pd.DataFrame({'subject_id': [f's{i:02}' for i in range(24)],
            'risk_group': ['no_risk', 'double_risk'] * 12,
            'power_alpha': rng.normal(size=24), 'power_delta': rng.normal(size=24)})
        model = Pipeline([('feature_selection', RecordingSelector(1)),
                          ('imputer', SimpleImputer(strategy='median')),
                          ('scale', StandardScaler()), ('model', LogisticRegression())])
        RecordingSelector.fits = []
        result = evaluate_nested_cv({'ec': frame}, {'ec': ['power_alpha', 'power_delta']}, {'lr': model},
            target_col='risk_group', positive_label='double_risk', negative_label='no_risk',
            n_outer_splits=3, n_inner_splits=2)
        self.assertEqual(len(RecordingSelector.fits), 9)
        for fold in range(1, 4):
            assignments = result['fold_assignments'].query('outer_fold == @fold')
            train = set(assignments.query("role == 'outer_train'").subject_id)
            calls = RecordingSelector.fits[(fold-1)*3:fold*3]
            self.assertEqual(calls[-1], train)
            for inner in (1, 2):
                validation = set(assignments.query('inner_validation_fold == @inner').subject_id)
                self.assertEqual(calls[inner-1], train - validation)
        self.assertEqual(result['predictions'].subject_id.nunique(), 24)
        self.assertEqual(result['feature_rankings'].groupby('outer_fold').selected.sum().tolist(), [1, 1, 1])

    def test_extreme_target_and_definition_exclusions(self):
        frame = pd.DataFrame({'subject_id': ['a', 'b', 'c'], 'condition': ['eyes_closed'] * 3,
            'risk_group': ['no_risk', 'APOE_only', 'double_risk'],
            'power_abs_alpha': [10., 100., -1.], 'microstate_1_gev': [.2] * 3,
            'complexity_hfd': [1.5] * 3, 'graph_degree': [2.] * 3,
            'paper_hfd_k82': [1.8, 1.9, 1.7], 'age': [50, 51, 52], 'sex': [0, 1, 0]})
        views, columns, specs = prepare_extreme_group_inputs(frame)
        self.assertEqual(views['eyes_closed'].subject_id.tolist(), ['a', 'c'])
        self.assertEqual(columns['eyes_closed'], ['power_abs_alpha', 'paper_hfd_k82'])
        self.assertEqual(views['eyes_closed'].iloc[0].power_abs_alpha, 1.)
        self.assertTrue(pd.isna(views['eyes_closed'].iloc[1].power_abs_alpha))
        self.assertEqual(int(specs.included.sum()), 2)


if __name__ == '__main__':
    unittest.main()
