"""Deterministic one-block observation masking and supervised contrastive loss.

Feature-level adaptation, not raw-video augmentation or a paper reproduction.
"""
import hashlib
import json
import math

import numpy as np
import torch
from torch import nn

MODES = ('ce', 'aug_ce', 'aug_supcon')
AUGMENT_VERSION = 'openface_one_valid_block_v1'


def mask_choices(mask, sample_ids, seed, epoch, *, augment, probability=.5):
    valid = mask.detach().cpu().numpy()
    if valid.dtype != np.bool_ or valid.ndim != 2 or len(sample_ids) != len(valid):
        raise ValueError('Expected bool block masks aligned with sample IDs')
    if not valid.any(axis=1).all() or not 0 <= probability <= 1:
        raise ValueError('Invalid masking probability or no valid block')
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError('Duplicate sample IDs in original batch')
    choices = []
    for view in range(2):
        selected = []
        for sample_id, row in zip(sample_ids, valid):
            key = json.dumps([AUGMENT_VERSION, int(seed), int(epoch), sample_id, view],
                             ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest(), 'big'))
            indices = np.flatnonzero(row)
            selected.append(int(rng.choice(indices)) if augment and len(indices) >= 2
                            and rng.random() < probability else -1)
        choices.append(selected)
    return choices


def make_views(data, sample_ids, seed, epoch, *, augment, probability=.5):
    choices = mask_choices(data['chunk_mask'], sample_ids, seed, epoch,
                           augment=augment, probability=probability)
    # Only visual inputs and labels cross this interface: context never enters training.
    views = {k: torch.cat([data[k], data[k]], dim=0).clone()
             for k in ('chunks', 'i3d', 'chunk_mask', 'labels')}
    views['chunks'].masked_fill_(~views['chunk_mask'][:, None, :], 0)
    n = len(sample_ids)
    for view, selected in enumerate(choices):
        for i, position in enumerate(selected):
            if position >= 0:
                views['chunks'][view*n+i, :, position] = 0
                views['chunk_mask'][view*n+i, position] = False
    return views, choices


def make_projector(seed):
    # Head creation does not consume the model's dropout stream (including CUDA).
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed) + 100000)
        return nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64))


def supervised_contrastive(z, labels, temperature=.1):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive finite temperature required')
    if z.ndim != 2 or labels.shape != (len(z),) or len(z) < 2 or not torch.isfinite(z).all():
        raise ValueError('Invalid contrastive vectors/labels')
    diagonal = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positives = labels[:, None].eq(labels[None, :]) & ~diagonal
    counts = positives.sum(1)
    if not (counts > 0).all():
        raise ValueError('Every anchor needs a positive view')
    scores = z @ z.T / temperature
    denominator = torch.logsumexp(scores.masked_fill(diagonal, -torch.inf), dim=1)
    positive_mean = scores.masked_fill(~positives, 0).sum(1) / counts
    return (denominator - positive_mean).mean()


def positive_statistics(labels, sample_ids):
    if len(labels) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError('Positive statistics require distinct original sample IDs')
    return {c: dict(anchors=2*labels.count(c),
                    cross_sample_positive_pairs=4*labels.count(c)*(labels.count(c)-1),
                    self_only_anchors=2 if labels.count(c)==1 else 0)
            for c in range(4)}
