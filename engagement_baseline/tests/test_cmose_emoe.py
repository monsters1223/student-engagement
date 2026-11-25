import unittest

import torch
import torch.nn.functional as F

from cmose_emoe import CMOSEEMOE, emoe_loss


class EMOETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.model = CMOSEEMOE().eval()
        self.x = dict(chunks=torch.randn(4, 147, 20), i3d=torch.randn(4, 1024),
                      chunk_mask=torch.ones(4, 20, dtype=torch.bool),
                      audio=torch.randn(4, 6), text=torch.randn(4, 768),
                      audio_mask=torch.tensor([False, True, False, True]),
                      text_mask=torch.tensor([False, False, True, True]))
        self.y = torch.arange(4)

    def test_missing_placeholders_cannot_influence_outputs_or_gradients(self):
        base = self.model(self.x)
        x = dict(self.x)
        for key in ('audio', 'text'):
            x[key] = x[key].masked_fill(~x[key + '_mask'][:, None], float('nan')).requires_grad_()
        out = self.model(x)
        for key in out:
            self.assertTrue(torch.equal(out[key], base[key]), key)
        weights = out['weights']
        torch.testing.assert_close(weights.sum(1), torch.ones(4))
        self.assertEqual(weights[~out['mask']].count_nonzero(), 0)
        loss = emoe_loss(out, self.y)
        loss['total'].backward()
        for key in ('audio', 'text'):
            grad = x[key].grad
            self.assertTrue(grad.isfinite().all())
            self.assertEqual(grad[~x[key + '_mask']].count_nonzero(), 0)
            self.assertGreater(grad[x[key + '_mask']].abs().sum().item(), 0)

    def test_singleton_skips_absent_experts(self):
        x = {k: v[:1] for k, v in self.x.items()}
        out = self.model.train()(x)
        self.assertEqual(out['logits'].shape, (1, 4))
        self.assertEqual(out['weights'].tolist(), [[1., 0., 0.]])
        loss = emoe_loss(out, self.y[:1])
        self.assertEqual(loss['entropy'].item(), 0.)
        self.assertEqual(loss['similarity'].item(), 0.)
        loss['total'].backward()
        for module in [self.model.audio, self.model.text, *self.model.expert_heads[1:]]:
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_balance_and_teacher_gradient_paths(self):
        out = self.model(self.x)
        terms = emoe_loss(out, self.y)
        expert_grad, router_grad = torch.autograd.grad(
            terms['similarity'], (out['expert_logits'], out['weights']), allow_unused=True, retain_graph=True)
        self.assertIsNone(expert_grad)
        self.assertGreater(router_grad.abs().sum().item(), 0.)
        teacher_grad, student_grad, shared_grad = torch.autograd.grad(
            terms['distill'], (out['expert_projection'], out['projection'], out['weights']),
            allow_unused=True)
        self.assertIsNone(teacher_grad)
        self.assertGreater(student_grad.abs().sum().item(), 0.)
        self.assertGreater(shared_grad.abs().sum().item(), 0.)
        isolated = dict(out, projection=out['projection'].detach().requires_grad_())
        teacher_grads = torch.autograd.grad(emoe_loss(isolated, self.y)['distill'],
                                            (out['expert_projection'], out['weights']), allow_unused=True)
        self.assertEqual(teacher_grads, (None, None))

    def test_reductions_against_ragged_reference(self):
        out = self.model(self.x)
        terms = emoe_loss(out, self.y)
        rows = []
        for i, valid in enumerate(out['mask']):
            y = self.y[i]
            logits = out['expert_logits'][i, valid].double()
            e = -logits.log_softmax(-1)[:, y]
            w = out['weights'][i, valid].double()
            q = 1 / (0.1 + e)
            q = q / q.sum()
            teacher = w @ out['expert_projection'][i, valid].double()
            dist = (teacher.softmax(0) - out['projection'][i].double().softmax(0)).square().mean()
            rows.append(torch.stack([e.mean(), len(w) * (w * w.log()).sum(),
                                     (w - q).square().mean(), dist]))
        for key, ref in zip(('expert_ce', 'entropy', 'similarity', 'distill'), torch.stack(rows).mean(0)):
            torch.testing.assert_close(terms[key].double(), ref, atol=1e-7, rtol=1e-5)
        fused = F.cross_entropy(out['logits'], self.y)
        ref = fused + terms['expert_ce'] + .1 * (terms['entropy'] + .1 * terms['similarity'] + terms['distill'])
        torch.testing.assert_close(terms['total'], ref)
        uniform = self.model(self.x, uniform=True)
        torch.testing.assert_close(uniform['weights'], torch.tensor(
            [[1, 0, 0], [.5, .5, 0], [.5, 0, .5], [1/3, 1/3, 1/3]]))
        ablation = emoe_loss(uniform, self.y, balance=False, distill=False)
        torch.testing.assert_close(ablation['total'], ablation['fused_ce'] + ablation['expert_ce'])
