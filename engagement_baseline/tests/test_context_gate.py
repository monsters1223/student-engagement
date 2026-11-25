import importlib,unittest
import torch
from cmose_context_gate import ContextGate
from cmose_standard_controls import StagedFusion
inputs=importlib.import_module('18_prepare_baseline_inputs')
class GateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(3)
        self.ref=inputs.CMOSEPilot(dict(hidden_dim=64,levels=3,kernel_size=3,dropout=.2),'visual')
        self.data=dict(chunks=torch.randn(3,147,20),i3d=torch.randn(3,1024),chunk_mask=torch.ones(3,20,dtype=torch.bool),audio=torch.randn(3,6),text=torch.randn(3,768),audio_mask=torch.tensor([False,True,True]),text_mask=torch.tensor([False,True,False]))
    def test_fixed_full_matches_existing_staged(self):
        old=StagedFusion(self.ref).eval();new=ContextGate(self.ref,'full').eval()
        new.audio.load_state_dict(old.audio.state_dict());new.text.load_state_dict(old.text.state_dict())
        torch.testing.assert_close(new(self.data)['logits'],old(self.data))
    def test_half_equals_learned_initialization(self):
        half=ContextGate(self.ref,'half').eval();learned=ContextGate(self.ref,'learned').eval()
        learned.load_state_dict(half.state_dict())
        torch.testing.assert_close(half(self.data)['logits'],learned(self.data)['logits'],rtol=0,atol=0)
    def test_masks_freeze_gradients_and_preservation(self):
        model=ContextGate(self.ref,'learned').train()
        self.assertFalse(model.reference.training)
        baseline=model(self.data)
        with torch.no_grad():visual=model.reference(self.data)
        torch.testing.assert_close(baseline['logits'][0],visual[0],rtol=0,atol=0)
        for name in ('audio','text'):
            self.data[name]=self.data[name].clone().requires_grad_()
            with torch.no_grad():self.data[name][~self.data[name+'_mask']]=float('nan')
        out=model(self.data)
        torch.testing.assert_close(out['logits'],baseline['logits'],rtol=0,atol=0)
        torch.nn.functional.cross_entropy(out['logits'],torch.tensor([0,1,3])).backward()
        self.assertTrue(all(p.grad is None for p in model.reference.parameters()))
        self.assertTrue(model.gate.weight.grad.abs().sum()>0)
        for name in ('audio','text'):
            self.assertTrue((self.data[name].grad[~self.data[name+'_mask']]==0).all())
        self.assertEqual(out['gate'][0].item(),0.)
if __name__=='__main__':unittest.main()
