import unittest
import torch
from torch.nn import functional as F
from visual_prior import training_loss,train_prior
class PriorTests(unittest.TestCase):
    def test_independent_formula_and_tau_zero_gradient(self):
        torch.manual_seed(2)
        z=torch.randn(5,4,requires_grad=True);y=torch.tensor([0,1,2,3,0]);prior=train_prior([237,1477,5650,816])
        loss=training_loss(z,y,prior,'la',1.)
        adjusted=z+prior.log()
        manual=torch.stack([-adjusted[i,y[i]]+torch.logsumexp(adjusted[i],0) for i in range(5)]).mean()
        torch.testing.assert_close(loss,manual)
        a=training_loss(z,y,prior,'la',0.);b=F.cross_entropy(z,y)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        for x,v in zip(torch.autograd.grad(a,[z],retain_graph=True),torch.autograd.grad(b,[z])):torch.testing.assert_close(x,v,rtol=0,atol=0)
    def test_prior_positive_train_counts_and_non_mutation(self):
        prior=train_prior([237,1477,5650,816]);self.assertAlmostEqual(prior.sum().item(),1.,places=6)
        z=torch.tensor([[0.,.2,.4,.6]],requires_grad=True);before=z.detach().clone()
        training_loss(z,torch.tensor([0]),prior,'la',1.).backward()
        torch.testing.assert_close(z.detach(),before,rtol=0,atol=0)
        with self.assertRaises(ValueError):train_prior([0,1,2,3])
if __name__=='__main__':unittest.main()
