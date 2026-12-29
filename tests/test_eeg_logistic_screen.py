import unittest
import numpy as np
import pandas as pd
from src.eeg_logistic_screen import logistic_screen_specs, screen_double_risk_logistic


def sample():
    rng=np.random.default_rng(31)
    rows=[]
    for i in range(180):
        group=['no_risk','double_risk','APOE_only'][i//60]
        age=float(rng.normal(55,3));sex=int(rng.integers(0,2))
        for condition in ['eyes_closed','eyes_open']:
            rows.append(dict(subject_id=f'sub-{i:03}',condition=condition,risk_group=group,
                age=age,sex=sex,power_rel_alpha=float(rng.normal(group=='double_risk',1)),
                n_epochs=100,APOE_risk_dosage=int(group!='no_risk')))
    return pd.DataFrame(rows)


class LogisticScreenTests(unittest.TestCase):
    def test_direction_intervals_and_exclusion_of_apoe_only(self):
        data=sample();before=data.copy(deep=True)
        result=screen_double_risk_logistic(data)
        self.assertEqual(len(result),2)
        self.assertTrue(result.status.eq('ok').all())
        self.assertTrue(result.n.eq(120).all())
        self.assertTrue(result.n_no_risk.eq(60).all())
        self.assertTrue((result.odds_ratio>1).all())
        self.assertTrue((result.ci_low<result.odds_ratio).all())
        self.assertTrue((result.q_fdr>=result.p_value).all())
        changed=data.copy();changed.loc[changed.risk_group=='APOE_only','power_rel_alpha']=1e9
        pd.testing.assert_frame_equal(result,screen_double_risk_logistic(changed))
        pd.testing.assert_frame_equal(data,before)

    def test_metadata_is_not_a_feature_and_definitions_are_flagged(self):
        data=sample()
        data['complexity_higuchi_fd_mean']=1.8
        data['microstate_0_timecov']=.2
        data['graph_degree_mean']=20.
        data['n_oscillatory_peaks']=3.
        specs=logistic_screen_specs(data).set_index('feature')
        self.assertNotIn('APOE_risk_dosage',specs.index)
        self.assertNotIn('n_epochs',specs.index)
        self.assertIn('n_oscillatory_peaks',specs.index)
        self.assertIn('recompute',specs.loc['complexity_higuchi_fd_mean','interpretation_note'])
        self.assertIn('foldwise',specs.loc['microstate_0_timecov','interpretation_note'])

    def test_constants_missingness_and_separation_are_not_silent_successes(self):
        data=sample()
        data['power_rel_constant']=1.
        data['power_rel_separation']=(data.risk_group=='double_risk').astype(float)
        data.loc[data.index[:5], 'power_rel_alpha']=np.nan
        result=screen_double_risk_logistic(data)
        self.assertTrue(result.query("feature=='power_rel_constant'").status.eq('constant_or_missing_feature').all())
        separated=result.query("feature=='power_rel_separation'")
        self.assertFalse(separated.status.eq('ok').any())
        self.assertTrue(separated.p_value.isna().all())
        self.assertGreater(result.query("feature=='power_rel_alpha'").n_excluded.sum(),0)

    def test_risk_labels_and_repeated_subjects_are_validated(self):
        data=sample()
        data.loc[0,'risk_group']='unknown'
        with self.assertRaises(ValueError):screen_double_risk_logistic(data)
        data=sample()
        with self.assertRaises(ValueError):screen_double_risk_logistic(pd.concat([data,data.iloc[:1]]))


if __name__=='__main__':unittest.main()
