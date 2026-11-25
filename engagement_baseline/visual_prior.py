"""Training-time logit adjustment; inference always uses unmodified logits."""
import math
import torch
from torch.nn import functional as F

MODES=('ce','la')


def train_prior(counts):
    counts=torch.as_tensor(counts,dtype=torch.float64)
    if counts.shape!=(4,) or not torch.isfinite(counts).all() or (counts<=0).any():
        raise ValueError('Four positive training class counts required')
    return (counts/counts.sum()).float()


def training_loss(logits,labels,prior,mode,tau=1.):
    if mode not in MODES or not math.isfinite(tau) or tau<0:
        raise ValueError('Unknown loss or invalid tau')
    prior=torch.as_tensor(prior,device=logits.device,dtype=logits.dtype)
    if prior.shape!=(4,) or not torch.isfinite(prior).all() or (prior<=0).any() or abs(prior.sum().item()-1)>1e-6:
        raise ValueError('Prior must be a positive four-class distribution')
    adjusted=logits+tau*prior.log() if mode=='la' else logits
    return F.cross_entropy(adjusted,labels)
