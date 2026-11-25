"""Train-only imbalance controls and frozen-reference staged fusion."""
import numpy as np
import torch
from torch import nn

CONTROL_MODES = {
    'visual_weighted': 'visual', 'visual_sampler': 'visual',
    'joint_weighted': 'visual_ac6_bert', 'joint_sampler': 'visual_ac6_bert',
    'staged_ce': 'visual_ac6_bert',
}


def class_weights(labels):
    labels = np.asarray(labels, dtype=np.int64)
    if not len(labels) or not np.isin(labels, [0,1,2,3]).all():
        raise ValueError('Invalid training labels')
    counts = np.bincount(labels, minlength=4)
    if (counts == 0).any():
        raise ValueError('Every training class must be present')
    weights = len(labels) / (4 * counts.astype(np.float64))
    return weights / weights.mean()


def epoch_indices(labels, seed, epoch, balanced):
    rng = np.random.default_rng(seed + epoch)
    if not balanced:
        return rng.permutation(len(labels))
    weights = class_weights(labels)[np.asarray(labels, dtype=np.int64)]
    return rng.choice(len(labels), size=len(labels), replace=True, p=weights/weights.sum())


class StagedFusion(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.reference = reference
        self.reference.requires_grad_(False)
        self.reference.eval()
        self.audio = nn.Linear(6,128)
        self.text = nn.Linear(768,128)

    def train(self, mode=True):
        super().train(mode)
        self.reference.eval()
        return self

    def forward(self, batch):
        with torch.no_grad():
            embedding, _ = self.reference.visual(batch['chunks'],batch['i3d'],batch['chunk_mask'])
        fused = embedding + self.audio(batch['audio']) * batch['audio_mask'][:,None]
        fused = fused + self.text(batch['text']) * batch['text_mask'][:,None]
        return self.reference.head(fused)
