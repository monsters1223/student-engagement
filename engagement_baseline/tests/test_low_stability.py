import importlib
import unittest
from pathlib import Path

import numpy as np


class StabilityControlsTests(unittest.TestCase):
    def module(self):
        self.assertTrue((Path(__file__).resolve().parents[1]/'low_stability.py').is_file(),'Stability analysis missing')
        return importlib.import_module('low_stability')

    def test_real_pr_points_null_and_ties(self):
        m=self.module()
        r=m.operating_points([1,0,1,0],[.9,.8,.7,.6])
        self.assertAlmostEqual(r['R_at_P_0.7']['recall'],.5)
        self.assertAlmostEqual(r['R_at_P_0.8']['precision'],1.)
        self.assertAlmostEqual(r['P_at_R_0.5']['precision'],1.)
        # Highest-ranked item is negative: the artificial (P=1,R=0) endpoint must not pass.
        r=m.operating_points([0,1,0,1],[.9,.8,.7,.6])
        self.assertIsNone(r['R_at_P_0.7']);self.assertIsNone(r['R_at_P_0.8'])
        self.assertIsNone(m.operating_points([1,1],[.2,.9])['R_at_P_0.7'])
        tied=m.operating_points([1,0],[.5,.5]);self.assertIsNone(tied['R_at_P_0.7'])

    def test_pairs_fixed_epoch_and_quality_boundaries(self):
        m=self.module()
        self.assertEqual(m.PARTNER,{42:43,43:44,44:42})
        self.assertEqual([m.quality_bin(x) for x in [0,.099,.1,.499,.5,.899,.9,1]],['lt10','lt10','10to50','10to50','50to90','50to90','90to100','90to100'])
        with self.assertRaises(ValueError):m.quality_bin(1.01)
        epochs=[[{'epoch':i}] for i in range(1,31)]
        self.assertEqual(m.final_predictions(epochs),[{'epoch':30}])
        with self.assertRaises(ValueError):m.final_predictions(epochs[:10])

    def test_joint_rules_hd_cap_is_one_sample_per_seed(self):
        m=self.module()
        deltas={s:dict(ap=.025,f1=.021,hd_count=-1) for s in [42,43,44]}
        c=m.stability_conditions(deltas,{42:True,43:True,44:False})
        self.assertTrue(all(c.values()))
        deltas[44]['hd_count']=-2
        self.assertFalse(m.stability_conditions(deltas,{42:True,43:True,44:True})['hd_no_seed_loses_more_than_one'])
        deltas[44]['ap']=0
        self.assertFalse(m.stability_conditions(deltas,{42:True,43:True,44:True})['ap_positive_all_three'])

    def test_ensemble_uses_distinct_same_source_members(self):
        m=self.module()
        def records(p):
            return [dict(sample_id=str(i),target=y,prediction=int(np.argmax(z)),probabilities=z,mask=[True,False,False],modality_state='x') for i,(y,z) in enumerate([(0,[p,0,1-p,0]),(2,[1-p,0,p,0])])]
        best={s:{'coupled':records(.5+(s-42)*.1),'i3d':records(.8),'openface':records(.7)} for s in [42,43,44]}
        control=m.ensemble_control(best)
        self.assertEqual(control[42]['partner'],43)
        self.assertEqual(control[44]['partner'],42)
        # Same perfect ranking ties: strict cross > comparator condition must fail.
        self.assertFalse(control[42]['cross_ap_above_all'])
        quality={str(i):dict(valid_frame_fraction='1.0',i3d_available='True') for i in range(2)}
        slices=m.stratified(best[42]['i3d'],quality)
        self.assertIsNone(slices['lt10']);self.assertIsNone(slices['i3d_missing'])
        self.assertEqual(slices['90to100']['low']['n'],2)


if __name__=='__main__':unittest.main()
