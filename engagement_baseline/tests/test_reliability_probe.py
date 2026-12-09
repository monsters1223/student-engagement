import importlib
import unittest
from pathlib import Path

import numpy as np


class ReliabilityProbeTests(unittest.TestCase):
    def module(self):
        self.assertTrue((Path(__file__).resolve().parents[1]/'reliability_probe.py').is_file(),'Reliability diagnostic missing')
        return importlib.import_module('reliability_probe')

    def fixtures(self):
        protocol=[];rows=[]
        for g in range(10):
            for k in range(2):
                sid=f'g{g}_x{k}';protocol.append(dict(sample_id=sid,component_id=f'g{g}',label_id=str(k)))
                for seed in (42,43,44):
                    rows.append(dict(sample_id=sid,component_id=f'g{g}',seed=str(seed),direction='I_low_OF_high' if k else 'OF_low_I_high',
                        I_correct=str(k),average_picks_I=str(k),binary_confidence_gap=str((2*k-1)*(.05+.01*g)),
                        max_four_probability_gap=str(.03*g-.1),four_entropy_OF_minus_I=str(.02*seed-.8),valid_frame_fraction=str(.5+.04*g)))
        return protocol,rows

    def test_features_ignore_label_seed_ids_and_group_metadata(self):
        m=self.module();_,rows=self.fixtures();a=rows[0]
        b={**a,'target':'invalid','I_correct':'invalid','seed':'nan','sample_id':'poison','component_id':'poison','label_boundary':'poison','agreement':'nan','audio_mask':'True'}
        np.testing.assert_array_equal(m.features([a],False),m.features([b],False))
        np.testing.assert_array_equal(m.features([a],True),m.features([b],True))
        self.assertEqual(m.features([a],False).shape,(1,2));self.assertEqual(m.features([a],True).shape,(1,5))
        np.testing.assert_array_equal(m.features([a],False),m.features([a],True)[:,:2])
        with self.assertRaises(ValueError):m.features([{**a,'valid_frame_fraction':'1.1'}],True)

    def test_group_map_and_crossfit_scaler_are_heldout_safe(self):
        m=self.module();protocol,rows=self.fixtures();folds=m.fold_map(protocol)
        altered=[{**r,'label_id':'999'} for r in protocol]
        self.assertEqual(folds,m.fold_map(altered))
        p,trace=m.cross_fit(rows,folds,expanded=True)
        self.assertEqual(len(trace),5);self.assertEqual(p.shape,(60,));self.assertTrue(np.isfinite(p).all())
        coverage=np.zeros(len(rows),dtype=int);x=m.features(rows,True)
        for t in trace:
            train=t['train_indices'];test=t['test_indices'];coverage[test]+=1
            self.assertFalse({rows[i]['component_id'] for i in train}&{rows[i]['component_id'] for i in test})
            self.assertFalse({rows[i]['sample_id'] for i in train}&{rows[i]['sample_id'] for i in test})
            np.testing.assert_allclose(t['scaler_mean'],x[train].mean(0),rtol=0,atol=1e-15)
            self.assertEqual(t['scaler_samples'],len(train))
            np.testing.assert_allclose(m.replay(t,x[test]),p[test],rtol=0,atol=1e-14)
        np.testing.assert_array_equal(coverage,1)
        for sid in {r['sample_id'] for r in rows}:
            self.assertEqual(len({folds[r['component_id']] for r in rows if r['sample_id']==sid}),1)

    def test_ties_retain_average_and_logloss_primary_sign(self):
        m=self.module()
        np.testing.assert_array_equal(m.choose([.5,.5,.49,.51],[1,0,1,0]),[1,0,0,1])
        a=m.summarize([1,0],[.9,.1],[1,0],[1,0],[0,2])
        b=m.summarize([1,0],[.7,.3],[1,0],[1,0],[0,2])
        self.assertLess(a['log_loss'],b['log_loss']);self.assertEqual(a['choice_correct'],2)


if __name__=='__main__':unittest.main()
