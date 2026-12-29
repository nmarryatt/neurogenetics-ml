import unittest

import mne
import numpy as np
import pandas as pd

from src.eeg_spectral_followup import extract_paired_regional_spectra, make_spectral_views, FEATURES


def recording(alpha, channels=('Fz', 'Pz')):
    sfreq = 100
    time = np.arange(800) / sfreq
    trace = (np.sin(2*np.pi*2*time) + alpha*np.sin(2*np.pi*11*time)) * 1e-6
    data = np.repeat(trace.reshape(4, 1, 200), len(channels), axis=1)
    return mne.EpochsArray(data, mne.create_info(list(channels), sfreq, 'eeg'),
        events=np.column_stack([np.arange(4)*200, np.zeros(4, int), np.ones(4, int)]), verbose=False)


class SpectralFollowupTests(unittest.TestCase):
    def test_known_spectrum_matching_channels_and_missing_regions(self):
        ec, eo = recording(2), recording(1, ('Pz', 'Fz', 'Oz'))
        eo.info['bads'] = ['Fz']
        result = extract_paired_regional_spectra(ec, eo,
            regions={'posterior': ('P',), 'frontal': ('F',)}, min_channels=1).set_index('condition')
        self.assertEqual(result.n_common_channels.tolist(), [1, 1])
        self.assertEqual(result.channels_posterior.tolist(), ['Pz', 'Pz'])
        self.assertTrue(result.regional_log_relative_alpha2_frontal.isna().all())
        self.assertGreater(result.loc['eyes_closed', 'regional_log_relative_alpha2_posterior'],
                           result.loc['eyes_open', 'regional_log_relative_alpha2_posterior'])
        self.assertEqual(result.n_spectral_windows.tolist(), [3, 3])
        self.assertEqual(ec.ch_names, ['Fz', 'Pz'])

    def test_subject_alignment_reactivity_direction_and_no_covariate_predictors(self):
        rows = []
        for subject, baseline in [('a', 10.), ('b', 20.), ('c', 30.)]:
            for condition, offset in [('eyes_closed', 0.), ('eyes_open', -2.)]:
                rows.append(dict(subject_id=subject, condition=condition,
                                 **{f: baseline+offset for f in FEATURES}))
        table = pd.DataFrame(rows).sample(frac=1, random_state=2)
        groups = pd.DataFrame(dict(subject_id=['c', 'a', 'b'],
            risk_group=['APOE_only', 'no_risk', 'double_risk'], age=[50, 51, 52]))
        views, columns = make_spectral_views(table, groups)
        self.assertEqual(views['regional_EC'].subject_id.tolist(), ['a', 'b'])
        self.assertEqual(len(columns['regional_EC']), 20)
        self.assertEqual(len(columns['regional_EC_plus_change']), 40)
        changes = views['regional_EC_plus_change'].filter(like='_EO_minus_EC')
        np.testing.assert_allclose(changes, -2.)
        self.assertFalse('age' in columns['regional_EC_plus_change'])
        with self.assertRaises(ValueError):
            make_spectral_views(table.iloc[:-1], groups)
        with self.assertRaises(ValueError):
            make_spectral_views(pd.concat([table, table.iloc[:1]]), groups)

    def test_rejected_epoch_gap_is_not_reconstructed(self):
        ec, eo = recording(1), recording(1)
        ec.events[:, 0] = np.arange(4)*400
        with self.assertRaisesRegex(ValueError, 'No contiguous'):
            extract_paired_regional_spectra(ec, eo, regions={'frontal': ('F',)}, min_channels=1)


if __name__ == '__main__':
    unittest.main()
