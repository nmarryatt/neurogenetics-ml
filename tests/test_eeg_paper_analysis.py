import unittest
import numpy as np
import pandas as pd
from src.eeg_paper_analysis import (make_risk_groups, contiguous_four_second_windows,
                                    integrate_band, compare_risk_groups, extract_paper_outcomes)


class PaperAnalysisTests(unittest.TestCase):
    def test_group_assignment_preserves_unknown_and_unsupported_cases(self):
        metadata=pd.DataFrame(dict(participant_id=['a','b','c','d','e'],
            APOE_haplotype=['e3/e3','e3/e4','e4/e4','e3/e3','e2/e3'],
            PICALM_rs3851179=['G/A ','A/A','G/G','G/G','A/A'], age=[55]*5,sex=[0]*5))
        result=make_risk_groups(metadata)
        self.assertEqual(result.risk_group.tolist(),['no_risk','APOE_only','double_risk','excluded','excluded'])
        metadata.loc[0,'APOE_haplotype']=None
        with self.assertRaises(ValueError):make_risk_groups(metadata)

    def test_windows_never_bridge_rejected_epochs(self):
        data=np.arange(5*2*4).reshape(5,2,4)
        windows=contiguous_four_second_windows(data,np.array([0,4,12,16,20]),2.)
        self.assertEqual(len(windows),3)
        np.testing.assert_array_equal(windows[0],np.concatenate([data[0],data[1]],axis=-1))
        np.testing.assert_array_equal(windows[1],np.concatenate([data[2],data[3]],axis=-1))
        nonoverlap=contiguous_four_second_windows(data,np.array([0,4,12,16,20]),2.,overlapping=False)
        self.assertEqual(len(nonoverlap),2)
        with self.assertRaises(ValueError):contiguous_four_second_windows(data,np.arange(5)*8,2.)

    def test_integration_has_explicit_endpoints(self):
        f=np.arange(0,40.25,.25)
        psd=np.ones((3,len(f)))
        np.testing.assert_allclose(integrate_band(psd,f,7.5,9.5),2)
        np.testing.assert_allclose(integrate_band(psd,f,1,30),29)

    def test_delta_ratio_above_one_is_not_clipped_or_dropped(self):
        import mne
        sfreq = 250
        time = np.arange(2000) / sfreq
        trace = np.sin(2 * np.pi * .75 * time) * 1e-6
        data = trace.reshape(4, 1, 500)
        epochs = mne.EpochsArray(data, mne.create_info(['Cz'], sfreq, 'eeg'),
                                events=np.column_stack([np.arange(4)*500, np.zeros(4,int), np.ones(4,int)]),
                                tmin=0, verbose=False)
        result = extract_paper_outcomes(epochs)
        self.assertGreater(result['paper_relative_delta'], 1)
        self.assertAlmostEqual(result['paper_log_relative_delta'],
                               np.log(result['paper_relative_delta']))
        self.assertEqual(result['n_spectral_windows'], 3)
        self.assertEqual(result['n_hfd_windows'], 2)
        self.assertTrue(np.isfinite(result['paper_hfd_k82']))

    def test_double_risk_vs_no_risk_is_a_direct_contrast(self):
        rng=np.random.default_rng(2)
        group=np.repeat(['no_risk','APOE_only','double_risk'],30)
        age=rng.normal(55,3,90);sex=rng.integers(0,2,90)
        outcome=np.repeat([0,1,3],30)+.2*age+.1*sex+rng.normal(0,.05,90)
        table=pd.DataFrame(dict(subject_id=np.arange(90),risk_group=group,age=age,sex=sex,example=outcome))
        omnibus,pairs=compare_risk_groups(table,['example'])
        values=pairs.set_index('contrast').beta
        self.assertAlmostEqual(values['double_risk - no_risk'],3,delta=.1)
        self.assertAlmostEqual(values['double_risk - APOE_only'],2,delta=.1)
        self.assertTrue((pairs.q_fdr>=pairs.p_value).all())
        self.assertLess(omnibus.p_value.iloc[0],.001)


if __name__=='__main__':unittest.main()
