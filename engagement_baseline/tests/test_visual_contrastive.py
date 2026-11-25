import importlib.util
import math
import unittest
from pathlib import Path

import torch


class ContrastiveTests(unittest.TestCase):
    def module(self):
        self.assertTrue((Path(__file__).resolve().parents[1]/'visual_contrastive.py').is_file(), 'augmentation/loss implementation missing')
        import visual_contrastive as m
        return m

    def test_mask_preserves_i3d_order_source_and_single_valid_block(self):
        m=self.module()
        x=torch.arange(3*147*20,dtype=torch.float32).reshape(3,147,20)
        mask=torch.ones(3,20,dtype=torch.bool);mask[1,1:]=False;mask[2,::2]=False
        data=dict(chunks=x,i3d=torch.randn(3,1024),chunk_mask=mask,labels=torch.tensor([0,1,2]))
        before={k:v.clone() for k,v in data.items()}
        # p=1 exercises the actual mask branch deterministically; production fixes p=.5.
        views,removed=m.make_views(data,['a','b','c'],42,0,augment=True,probability=1.)
        self.assertEqual(removed[0][1],-1)
        self.assertEqual(removed[1][1],-1)
        self.assertTrue(torch.equal(views['i3d'],torch.cat([data['i3d']]*2)))
        for view in range(2):
            for i in range(3):
                row=view*3+i;k=removed[view][i]
                expected=data['chunks'][i].masked_fill(~mask[i][None,:],0).clone()
                expected_mask=mask[i].clone()
                if k>=0:
                    self.assertTrue(mask[i,k]);expected[:,k]=0;expected_mask[k]=False
                self.assertTrue(torch.equal(views['chunks'][row],expected))
                self.assertTrue(torch.equal(views['chunk_mask'][row],expected_mask))
        self.assertTrue(all(torch.equal(data[k],v) for k,v in before.items()))
        again,other=m.make_views(data,['a','b','c'],42,0,augment=True,probability=1.)
        self.assertEqual(removed,other);self.assertTrue(torch.equal(again['chunks'],views['chunks']))
        state=torch.get_rng_state().clone()
        for epoch in range(40):
            _,choices=m.make_views(data,['a','b','c'],42,epoch,augment=True)
            self.assertTrue(all(k==-1 or mask[i,k] for view in choices for i,k in enumerate(view)))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        a,choices=m.make_views(data,['a','b','c'],42,0,augment=False)
        self.assertEqual(choices,[[-1]*3,[-1]*3])
        self.assertTrue(torch.equal(a['chunks'][:3],a['chunks'][3:]))

    def test_supcon_against_explicit_loops_and_gradients(self):
        m=self.module();torch.manual_seed(9)
        h=torch.randn(6,64,dtype=torch.float64,requires_grad=True)
        labels=torch.tensor([0,1,0,0,1,0]);z=torch.nn.functional.normalize(h,dim=1,eps=1e-12)
        terms=[]
        for i in range(6):
            scores=[(z[i]*z[j]).sum()/.1 for j in range(6) if j!=i]
            denominator=torch.logsumexp(torch.stack(scores),0)
            positives=[(z[i]*z[j]).sum()/.1 for j in range(6) if j!=i and labels[i]==labels[j]]
            terms.append(denominator-torch.stack(positives).mean())
        actual=m.supervised_contrastive(z,labels,.1)
        torch.testing.assert_close(actual,torch.stack(terms).mean(),rtol=1e-12,atol=1e-12)
        actual.backward();self.assertTrue(torch.isfinite(h.grad).all());self.assertGreater(h.grad.norm().item(),0)
        for n in (2,4):
            z=torch.nn.functional.normalize(torch.randn(n,64),dim=1)
            self.assertTrue(torch.isfinite(m.supervised_contrastive(z,torch.zeros(n,dtype=torch.long),.1)))
        self.assertAlmostEqual(m.supervised_contrastive(torch.ones(2,64)/8,torch.tensor([0,0]),.1).item(),0.)
        with self.assertRaises(ValueError):m.supervised_contrastive(torch.eye(2),torch.tensor([0,1]),.1)

    def test_projection_rng_and_cross_sample_positive_accounting(self):
        m=self.module();torch.manual_seed(11);before=torch.get_rng_state().clone()
        head=m.make_projector(42)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        h=torch.randn(8,128,requires_grad=True)
        z=torch.nn.functional.normalize(head(h),dim=1,eps=1e-12)
        loss=m.supervised_contrastive(z,torch.tensor([0,1,1,3]*2),.1);loss.backward()
        self.assertGreater(h.grad.norm().item(),0)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))
        stats=m.positive_statistics([0,1,1,3],['a','b','c','d'])
        self.assertEqual(stats[0],dict(anchors=2,cross_sample_positive_pairs=0,self_only_anchors=2))
        self.assertEqual(stats[1],dict(anchors=4,cross_sample_positive_pairs=8,self_only_anchors=0))


if __name__=='__main__':unittest.main()
