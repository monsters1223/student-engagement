import unittest
import torch
from torch.nn import functional as F
from cmose_emoe import emoe_loss
from cmose_emoe_weighted import weighted_emoe_loss, class_weights

class WeightedTests(unittest.TestCase):
    def sample(self):
        torch.manual_seed(3)
        mask=torch.tensor([[1,0,0],[1,1,1],[1,1,0]],dtype=torch.bool)
        weights=mask.float()/mask.sum(1,keepdim=True)
        return dict(mask=mask,weights=weights,valid_log_weights=weights.clamp_min(1e-9).log()*mask,
                    logits=torch.randn(3,4,requires_grad=True),expert_logits=torch.randn(3,3,4,requires_grad=True),
                    projection=torch.randn(3,128,requires_grad=True),expert_projection=torch.randn(3,3,128,requires_grad=True))
    def test_independent_formula_and_masked_gradients(self):
        out=self.sample();y=torch.tensor([0,2,3]);w=class_weights([237,1477,5650,816])
        loss=weighted_emoe_loss(out,y,class_weight=w,balance=False,distill=False)['total']
        terms=[]
        for i in range(3):
            fused=-out['logits'][i].log_softmax(0)[y[i]]
            expert=torch.stack([-out['expert_logits'][i,j].log_softmax(0)[y[i]] for j in range(3) if out['mask'][i,j]]).mean()
            terms.append(w[y[i]]*(fused+expert))
        expected=torch.stack(terms).sum()/w[y].sum()
        torch.testing.assert_close(loss,expected)
        loss.backward()
        self.assertTrue(torch.equal(out['expert_logits'].grad[~out['mask']],torch.zeros_like(out['expert_logits'].grad[~out['mask']])))
    def test_all_ones_restores_objective_and_gradients(self):
        out=self.sample();y=torch.tensor([0,2,3]);params=[out['logits'],out['expert_logits']]
        a=emoe_loss(out,y,balance=False,distill=False)['total']
        b=weighted_emoe_loss(out,y,class_weight=torch.ones(4),balance=False,distill=False)['total']
        torch.testing.assert_close(a,b)
        for x,z in zip(torch.autograd.grad(a,params,retain_graph=True),torch.autograd.grad(b,params)):
            torch.testing.assert_close(x,z)
    def test_weight_scale_and_counts(self):
        w=class_weights([237,1477,5650,816]);self.assertAlmostEqual(w.mean().item(),1.,places=6)
        torch.testing.assert_close(w*torch.tensor([237,1477,5650,816]),torch.full((4,),float(w[0]*237)))
        with self.assertRaises(ValueError):class_weights([0,1,2,3])
if __name__=='__main__':unittest.main()
