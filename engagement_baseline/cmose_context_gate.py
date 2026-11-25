"""Frozen visual reference with fixed or sample-dependent context strength."""
import torch
from torch import nn

MODES = ('full', 'half', 'learned')


class ContextGate(nn.Module):
    def __init__(self, reference, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.reference = reference.requires_grad_(False).eval()
        self.audio = nn.Linear(6, 128)
        self.text = nn.Linear(768, 128)
        self.gate = nn.Linear(386, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.gate.requires_grad_(mode == 'learned')

    def train(self, mode=True):
        super().train(mode)
        self.reference.eval()
        return self

    def forward(self, batch):
        with torch.no_grad():
            h, _ = self.reference.visual(batch['chunks'], batch['i3d'], batch['chunk_mask'])
            visual_logits = self.reference.head(h)
        context = []
        masks = []
        for name, encoder in [('audio', self.audio), ('text', self.text)]:
            valid = batch[name+'_mask']
            if valid.dtype != torch.bool or valid.shape != (len(h),):
                raise ValueError('Expected independent boolean context masks')
            c = torch.zeros_like(h)
            if valid.any():
                c[valid] = encoder(batch[name][valid])
            context.append(c)
            masks.append(valid)
        available = masks[0] | masks[1]
        strength = h.new_zeros(len(h))
        if available.any():
            if self.mode == 'learned':
                features = torch.cat([h, *context, torch.stack(masks, 1).to(h.dtype)], 1)
                strength[available] = self.gate(features[available]).sigmoid().squeeze(1)
            else:
                strength[available] = 1. if self.mode == 'full' else .5
        logits = self.reference.head(h + strength[:,None]*(context[0]+context[1]))
        # Ensure the natural V condition returns the exact frozen reference output.
        logits = torch.where(available[:,None], logits, visual_logits)
        return dict(logits=logits, visual_logits=visual_logits, gate=strength)
