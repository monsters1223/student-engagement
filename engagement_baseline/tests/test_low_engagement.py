import importlib
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import average_precision_score


class LowEngagementTests(unittest.TestCase):
    def module(self):
        from pathlib import Path
        self.assertTrue((Path(__file__).resolve().parents[1]/'cmose_low_engagement.py').is_file(), 'Low pilot module missing')
        return importlib.import_module('cmose_low_engagement')

    def test_experts_are_independent_and_invalid_blocks_are_inert(self):
        m=self.module();torch.set_num_threads(1)
        data=dict(chunks=torch.randn(3,147,20,requires_grad=True),i3d=torch.randn(3,1024,requires_grad=True),chunk_mask=torch.ones(3,20,dtype=torch.bool))
        data['chunk_mask'][:,4:9]=False
        for name,absent in [('i3d','chunks'),('openface','i3d')]:
            model=m.make_model(42,name).eval();p=model(data)
            p.sum().backward()
            self.assertIsNone(data[absent].grad)
            poisoned={**data,absent:torch.full_like(data[absent],float('nan'))}
            self.assertTrue(torch.equal(p,model(poisoned)))
            for x in ('i3d','chunks'):data[x].grad=None
        model=m.make_model(42,'openface').eval();p=model(data)
        changed={**data,'chunks':data['chunks'].detach().clone()};changed['chunks'][:,:,4:9]=float('nan')
        self.assertTrue(torch.equal(p,model(changed)))
        with self.assertRaises(ValueError):model({**data,'chunk_mask':torch.zeros_like(data['chunk_mask'])})
        coupled=m.make_model(42,'coupled')
        of=m.make_model(42,'openface');i3d=m.make_model(42,'i3d')
        self.assertTrue(all(torch.equal(v,of.tcn.state_dict()[k]) for k,v in coupled.visual.tcn.state_dict().items()))
        self.assertTrue(all(torch.equal(v,i3d.projection.state_dict()[k]) for k,v in coupled.visual.i3d_projection.state_dict().items()))

    def test_probability_fusion_low_threshold_and_ap_selection(self):
        m=self.module()
        def rec(s,y,z):return dict(sample_id=s,target=y,logits=z,prediction=int(np.argmax(z)),mask=[True,False,False],modality_state='x')
        a=[rec('a',0,[1.,.8,1.1,-2.]),rec('b',2,[-2.,-1.,2.,0.]),rec('c',1,[0.,2.,1.,0.])]
        b=[rec('a',0,[-1.,3.,0.,0.]),rec('b',2,[1.,0.,0.,0.]),rec('c',1,[0.,0.,3.,0.])]
        fused=m.fuse(a,b)
        for x,y,z in zip(a,b,fused):
            np.testing.assert_allclose(z['probabilities'],(m.probabilities(x)+m.probabilities(y))/2,rtol=0,atol=1e-15)
        metrics=m.score(a)
        self.assertNotEqual(int(np.argmax(a[0]['logits']))<2,sum(m.probabilities(a[0])[:2])>=.5)
        self.assertAlmostEqual(metrics['low']['ap'],average_precision_score([1,0,1],[sum(m.probabilities(x)[:2]) for x in a]))
        self.assertEqual(m.best_epoch([{'metrics':{'overall':{'low':{'ap':v}}}} for v in [.5,.7,.7,.6]]),2)
        self.assertIsNone(m.score([a[1]])['low']['ap'])
        self.assertIsNone(m.score([a[1]])['hd_low_recall'])
        with self.assertRaises(ValueError):m.fuse(a,list(reversed(b)))
        with self.assertRaises(ValueError):m.score([a[0],a[0]])

    def test_head_initialization_does_not_reseed_cuda_generators(self):
        m=self.module()
        # torch.manual_seed also resets CUDA; local classifier initialization must not call it.
        for name in ('i3d','openface'):
            with patch.object(torch,'manual_seed',wraps=torch.manual_seed) as seed_all:
                m.make_model(42,name)
            self.assertEqual([c.args for c in seed_all.call_args_list],[(42,)])


if __name__=='__main__':unittest.main()
