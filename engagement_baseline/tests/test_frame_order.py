import unittest
from pathlib import Path
import torch
import numpy as np


class FrameOrderTests(unittest.TestCase):
    def module(self):
        self.assertTrue((Path(__file__).resolve().parents[1]/'cmose_frame_order.py').exists(),'frame implementation missing')
        import cmose_frame_order as m
        return m

    def test_sampling_covers_original_chunk_bins_and_masks(self):
        m=self.module();x=np.repeat(np.arange(320,dtype=np.float32)[:,None],49,axis=1)
        valid=np.ones(320,bool);valid[0:16]=False;valid[5]=True
        sampled,mask,indices=m.sample_frames(x,valid)
        self.assertEqual(sampled.shape,(49,160));self.assertEqual(mask.shape,(160,))
        self.assertEqual(int(mask[:8].sum()),1)
        self.assertTrue(np.array_equal(sampled[:,~mask],np.zeros((49,int((~mask).sum())))))
        self.assertTrue(np.all(indices[mask]>=0));self.assertTrue(np.all(indices[~mask]==-1))
        np.testing.assert_array_equal(sampled[:,mask],x[indices[mask]].T)
        self.assertTrue((np.diff(indices[mask])>=0).all())
        _,short,idx=m.sample_frames(x[:2],np.array([False,True]))
        self.assertTrue(short.any());self.assertTrue(np.all(idx[short]==1))
        with self.assertRaises(ValueError):m.sample_frames(x,np.zeros(320,bool))

    def test_shuffle_preserves_multiset_masks_and_rng(self):
        m=self.module();torch.manual_seed(10)
        chunks=torch.randn(3,49,160);mask=torch.ones(3,160,dtype=torch.bool);mask[:,::3]=False
        before=chunks.clone();rng=torch.get_rng_state().clone()
        shuffled,perms=m.shuffle_within(chunks,mask,['a','b','c'],42)
        again,p=m.shuffle_within(chunks,mask,['a','b','c'],42)
        self.assertEqual(perms,p);self.assertTrue(torch.equal(shuffled,again))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertTrue(torch.equal(chunks,before))
        for row in range(3):
            for block in range(20):
                slots=np.flatnonzero(mask[row,block*8:(block+1)*8].numpy())+block*8
                # Exact input vectors and invalid slots are preserved, not just marginals.
                for dest,source in zip(slots,perms[row][block]):
                    self.assertTrue(torch.equal(shuffled[row,:,dest],chunks[row,:,source]))
                self.assertEqual(sorted(perms[row][block]),slots.tolist())
        self.assertTrue(torch.equal(shuffled.masked_select(~mask[:,None,:]),chunks.masked_select(~mask[:,None,:])))

    def test_common_weights_identical_and_forward_visual_only(self):
        m=self.module();torch.set_num_threads(1)
        stat=m.make_model(42,'statistics');ordered=m.make_model(42,'ordered');shuffled=m.make_model(42,'within_shuffle')
        self.assertEqual(m.digest_common(stat),m.digest_common(ordered))
        self.assertTrue(all(torch.equal(v,shuffled.state_dict()[k]) for k,v in ordered.state_dict().items()))
        self.assertLess(sum(p.numel() for p in ordered.parameters()),sum(p.numel() for p in stat.parameters()))
        data=dict(chunks=torch.randn(2,49,160),i3d=torch.randn(2,1024),chunk_mask=torch.ones(2,160,dtype=torch.bool))
        ordered.eval()
        with torch.no_grad():
            ref=ordered(data);data['audio']=torch.full((2,6),float('nan'));self.assertTrue(torch.equal(ref,ordered(data)))
        self.assertEqual(ref.shape,(2,4))

    def test_preparation_cannot_write_into_original_inputs(self):
        self.module()
        import cmose_frame_inputs as source
        self.assertTrue(hasattr(source,'validate_destination'),'destination guard missing')
        for folder in (source.RAW,source.RAW/'child',source.ROOT,source.ROOT/'data/cmose_cache/visual_v1'):
            with self.assertRaises(ValueError):source.validate_destination(folder)
        source.validate_destination(source.ROOT/'results/frame_order_unit_safe')


if __name__=='__main__':unittest.main()
