"""Class-weighted supervision only; frozen EMOE representation and masks."""
import torch
from torch.nn import functional as F
from cmose_emoe import emoe_loss


def class_weights(counts):
    counts = torch.as_tensor(counts, dtype=torch.float64)
    if counts.shape != (4,) or not torch.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError('Four positive training class counts required')
    weights = counts.sum() / (4 * counts)
    return (weights / weights.mean()).float()


def weighted_emoe_loss(out, labels, *, class_weight, balance=False, distill=False):
    if balance or distill:
        raise ValueError('Weighted-only comparison excludes balance and distillation')
    terms = emoe_loss(out, labels, balance=False, distill=False)
    weights = torch.as_tensor(class_weight, device=out['logits'].device, dtype=out['logits'].dtype)
    if weights.shape != (4,) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Four finite positive class weights required')
    mask = out['mask']
    sample_weights = weights[labels]
    expert_errors = torch.zeros_like(out['weights'])
    expert_errors[mask] = F.cross_entropy(out['expert_logits'][mask],
                                         labels[:, None].expand_as(mask)[mask], reduction='none')
    fused = F.cross_entropy(out['logits'], labels, reduction='none')
    expert = expert_errors.sum(1) / mask.sum(1)
    terms['unweighted_fused_ce'] = terms['fused_ce']
    terms['unweighted_expert_ce'] = terms['expert_ce']
    terms['fused_ce'] = (sample_weights * fused).sum() / sample_weights.sum()
    terms['expert_ce'] = (sample_weights * expert).sum() / sample_weights.sum()
    terms['total'] = terms['fused_ce'] + terms['expert_ce']
    # Unweighted values are useful diagnostics; total still uses only weighted CE.
    return terms
