"""Regressions for silent genotype mislabelling and subject-row conflicts."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.metadata_utils import add_genotype_group_columns, add_risk_dosage_columns, allele_dosage
from src.eeg_modelling_data import make_subject_level_datasets, validate_subject_feature_table
from src.eeg_modelling_models import prepare_xy
from test_microstate_exclusion import feature_table


class InputValidationTests(unittest.TestCase):
    def test_missing_genotypes_stay_unknown_and_valid_alleles_are_exact(self):
        frame = pd.DataFrame({'APOE_haplotype': [None, pd.NA, '', ' e4 / e3 ', 'e4/e4', 'e2/e3'],
                              'PICALM_rs3851179': [None, pd.NA, '', 'G/A ', 'G/G', 'A/A']})
        original = frame.copy(deep=True)
        result = add_genotype_group_columns(add_risk_dosage_columns(frame))
        self.assertTrue(result.loc[:2, ['APOE_group', 'PICALM_group',
                                       'APOE_risk_dosage', 'PICALM_risk_dosage']].isna().all().all())
        self.assertEqual(result.loc[3:, 'APOE_risk_dosage'].tolist(), [1, 2, 0])
        self.assertEqual(result.loc[3:, 'APOE_group'].tolist(), ['e4_carrier', 'e4_carrier', 'non_e4'])
        self.assertEqual(result.loc[3:, 'PICALM_group'].tolist(), ['AA_AG', 'GG', 'AA_AG'])
        pd.testing.assert_frame_equal(frame, original)

    def test_invalid_genotypes_are_rejected_before_grouping_or_dosage(self):
        for value in ['unknown', 'e3', 'e3/e4/e4', 'e3/e40', 'e9/e4']:
            for function in [add_genotype_group_columns, add_risk_dosage_columns]:
                with self.subTest(value=value, function=function.__name__), self.assertRaises(ValueError):
                    function(pd.DataFrame({'APOE_haplotype': [value]}))
        for value in ['G/T', 'unknown', 'GG']:
            with self.assertRaises(ValueError):
                add_genotype_group_columns(pd.DataFrame({'PICALM_rs3851179': [value]}))
        self.assertEqual(allele_dosage('e4/e3', 'e4'), 1)
        with self.assertRaises(ValueError): allele_dosage('unknown', 'e4')

    def test_binary_encoding_rejects_typos_and_preserves_missing_target_policy(self):
        frame = pd.DataFrame({'APOE_group': ['non_e4', 'e4_carrier', pd.NA], 'power_alpha': [1., 2., 3.]})
        prepared, X, y, columns = prepare_xy(frame, ['power_alpha'])
        self.assertEqual(y.tolist(), [0, 1])
        self.assertEqual(prepared.index.tolist(), [0, 1])
        frame.loc[0, 'APOE_group'] = 'non-e4'
        with self.assertRaises(ValueError): prepare_xy(frame, ['power_alpha'])
        other = pd.DataFrame({'target': ['control', 'case'], 'power_alpha': [1., 2.]})
        self.assertEqual(prepare_xy(other, ['power_alpha'], target_col='target',
                                   positive_label='case', negative_label='control')[2].tolist(), [0, 1])
        with self.assertRaises(ValueError): prepare_xy(other, ['target'], target_col='target',
                                                      positive_label='case', negative_label='control')

    def test_conflicting_metadata_never_gets_silently_reshaped(self):
        for column, value in [('split', 'test'), ('APOE_group', 'e4_carrier'),
                              ('age', 60), ('cv_fold', 3)]:
            data = feature_table()
            data.loc[1, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                make_subject_level_datasets(data)
        data = feature_table()
        with self.assertRaises(ValueError): make_subject_level_datasets(pd.concat([data, data.iloc[:1]]))
        data.loc[0, 'condition'] = 'unknown'
        with self.assertRaises(ValueError): validate_subject_feature_table(data)
        data = feature_table()
        data.loc[0:1, 'cv_fold'] = 0
        with self.assertRaises(ValueError): make_subject_level_datasets(data)

    def test_graph_notebook_example_runs_from_its_explicit_imports(self):
        import mne
        path = Path(__file__).resolve().parents[1] / 'notebooks/exploratory/Exploring_EEG_Features.ipynb'
        notebook = json.loads(path.read_text())
        source = next(''.join(c['source']) for c in notebook['cells']
                      if 'integration = _graph_integration_metrics(' in ''.join(c.get('source', [])))
        rng = np.random.default_rng(7)
        epochs = mne.EpochsArray(rng.normal(0, 1e-6, (10, 8, 500)),
            mne.create_info(['Fz', 'Cz', 'Pz', 'Oz', 'F3', 'F4', 'P3', 'P4'], 250, 'eeg'), tmin=0, verbose=False)
        namespace = dict(np=np, pd=pd, example_epochs=epochs)
        exec(compile(source, str(path), 'exec'), namespace)
        self.assertIn('alpha_graph_global_efficiency', namespace['example_connectivity_summary'])
        self.assertEqual(namespace['matrix'].shape, (8, 8))


if __name__ == '__main__': unittest.main()
