import importlib,unittest
import torch
from cmose_context_gate03 import ContextGate
from cmose_context_gate import ContextGate as Original
inputs=importlib.import_module('18_prepare_baseline_inputs')
class FixedTests(unittest.TestCase):
    def ref(self):return inputs.CMOSEPilot(dict(hidden_dim=64,levels=3,kernel_size=3,dropout=.2),'visual')
    def test_formula_and_original_initialization(self):
        torch.set_num_threads(1);torch.manual_seed(42);model=ContextGate(self.ref(),'third').eval()
        torch.manual_seed(42);old=Original(self.ref(),'learned').eval()
        self.assertTrue(all(torch.equal(v,old.state_dict()[k]) for k,v in model.state_dict().items()))
        x=dict(chunks=torch.randn(3,147,20),i3d=torch.randn(3,1024),chunk_mask=torch.ones(3,20,dtype=torch.bool),audio=torch.randn(3,6),text=torch.randn(3,768),audio_mask=torch.tensor([False,True,True]),text_mask=torch.tensor([False,True,False]))
        out=model(x)
        h,_=model.reference.visual(x['chunks'],x['i3d'],x['chunk_mask'])
        context=model.audio(x['audio'])*x['audio_mask'][:,None]+model.text(x['text'])*x['text_mask'][:,None]
        torch.testing.assert_close(out['logits'],model.reference.head(h+.3*context))
        torch.testing.assert_close(out['logits'][0],model.reference(x)[0],rtol=0,atol=0)
        self.assertEqual(out['gate'][0].item(),0.)
        torch.testing.assert_close(out['gate'][1:],torch.full((2,),.3))
        original=out['logits'].clone()
        for n in ('audio','text'):x[n][~x[n+'_mask']]=float('nan')
        torch.testing.assert_close(model(x)['logits'],original,rtol=0,atol=0)
        torch.nn.functional.cross_entropy(model(x)['logits'],torch.tensor([0,1,3])).backward()
        self.assertTrue(all(p.grad is None for p in model.reference.parameters()))
        self.assertTrue(all(p.grad is None for p in model.gate.parameters()))
if __name__=='__main__':unittest.main()
