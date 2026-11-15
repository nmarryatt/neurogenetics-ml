import unittest
import numpy as np
import pandas as pd
from src.eeg_associations import analyse_genotype_associations


def sample():
    rng = np.random.default_rng(14)
    rows=[]
    # Deliberately replicate the cohort's missing noncarrier/GG cell.
    for i in range(90):
        apoe = int(i >= 30)
        picalm = int(i >= 60)
        age = rng.normal(55, 3)
        sex = int(rng.integers(0, 2))
        for condition in ['eyes_open', 'eyes_closed']:
            rows.append(dict(subject_id=f'sub-{i}', condition=condition,
                             APOE_group='e4_carrier' if apoe else 'non_e4',
                             PICALM_group='GG' if picalm else 'AA_AG', age=age, sex=sex,
                             example=2*apoe+3*picalm+0.2*age+0.4*sex+rng.normal(0, .1)))
    return pd.DataFrame(rows)


class AssociationTests(unittest.TestCase):
    def test_joint_contrasts_and_multiple_testing(self):
        specs=pd.DataFrame([dict(feature='example', family='test', transform='identity')])
        result=analyse_genotype_associations(sample(), specs)
        self.assertEqual(len(result), 6)
        joint=result.query("model == 'APOE_PICALM_age_sex'")
        self.assertTrue((joint.status == 'ok').all())
        self.assertTrue(np.allclose(joint.query("term == 'APOE'").beta, 2, atol=.1))
        self.assertTrue(np.allclose(joint.query("term == 'PICALM_GG'").beta, 3, atol=.1))
        self.assertTrue((result.q_fdr >= result.p_value).all())
        self.assertTrue((result.n == 90).all())  # Do not pool repeated condition rows.
        marginal=result.query("model == 'APOE_age_sex'")
        self.assertTrue((marginal.beta > 3).all())

    def test_missing_constant_and_nonpositive_features_are_visible(self):
        data=sample()
        data['constant']=1.
        data['positive']=10**(data.example/10)
        data.loc[0, 'positive']=0
        specs=pd.DataFrame([dict(feature=f, family='test', transform=t) for f,t in
                            [('constant','identity'),('positive','log10'),('absent','identity')]])
        result=analyse_genotype_associations(data,specs)
        self.assertTrue((result.query("feature == 'constant'").status == 'insufficient_or_constant_outcome').all())
        self.assertTrue((result.query("feature == 'absent'").status == 'feature_absent').all())
        log=result.query("feature == 'positive' and condition == 'eyes_open'")
        self.assertTrue((log.n_excluded == 1).all())
        self.assertTrue((log.n_nonpositive == 1).all())
        self.assertTrue(np.isfinite(log.ratio).all())

    def test_invalid_subject_metadata_is_rejected(self):
        specs=pd.DataFrame([dict(feature='example',family='test',transform='identity')])
        data=sample()
        data.loc[0,'APOE_group']='non_e4'
        data.loc[1,'APOE_group']='e4_carrier'
        with self.assertRaises(ValueError): analyse_genotype_associations(data,specs)
        with self.assertRaises(ValueError): analyse_genotype_associations(pd.concat([sample(),sample().iloc[:1]]),specs)


if __name__ == '__main__': unittest.main()
