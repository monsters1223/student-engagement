"""Feature-level EMOE adaptation for four-class CMOSE. Expert order: V, A, T."""
import torch
from torch import nn
from torch.nn import functional as F

from cmose_visual import VisualBackbone


class PredictionHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.classifier = nn.Linear(width, 4)

    def forward(self, h):
        projection = h + self.residual(h)
        return projection, self.classifier(projection)


class CMOSEEMOE(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisualBackbone(hidden_dim=64, levels=3, kernel_size=3, dropout=0.2)
        width = self.visual.output_dim
        self.audio = nn.Linear(6, width)
        self.text = nn.Linear(768, width)
        self.expert_heads = nn.ModuleList(PredictionHead(width) for _ in range(3))
        self.fused_head = PredictionHead(width)
        self.router_in = nn.Linear(3 * width, 48)
        self.router_out = nn.Linear(48, 3)

    def forward(self, batch, *, uniform=False):
        visual, _ = self.visual(batch['chunks'], batch['i3d'], batch['chunk_mask'])
        size, width = visual.shape
        masks = [torch.ones(size, dtype=torch.bool, device=visual.device)]
        features = [visual]
        v_projection, v_logits = self.expert_heads[0](visual)
        projections, logits = [v_projection], [v_logits]
        for name, encoder, head in [('audio', self.audio, self.expert_heads[1]),
                                    ('text', self.text, self.expert_heads[2])]:
            valid = batch[name + '_mask']
            if valid.dtype != torch.bool or valid.shape != (size,):
                raise ValueError(f'{name}_mask must be boolean [B]')
            if batch[name].shape != (size, encoder.in_features):
                raise ValueError(f'Invalid {name} feature shape')
            masks.append(valid)
            h = visual.new_zeros((size, width))
            u = torch.zeros_like(h)
            z = visual.new_zeros((size, 4))
            if valid.any():
                observed = encoder(batch[name][valid])
                observed_projection, observed_logits = head(observed)
                h[valid], u[valid], z[valid] = observed, observed_projection, observed_logits
            features.append(h)
            projections.append(u)
            logits.append(z)

        mask = torch.stack(masks, dim=1)
        experts = torch.stack(features, dim=1)
        if uniform:
            scores = visual.new_zeros(mask.shape)
        else:
            hidden = F.normalize(self.router_in(experts.flatten(1)), dim=1)
            scores = self.router_out(F.relu(hidden)) / 0.1
        log_probs = F.log_softmax(scores.masked_fill(~mask, -torch.inf), dim=1)
        weights = log_probs.exp()
        projection, fused_logits = self.fused_head((weights.unsqueeze(-1) * experts).sum(1))
        return {'logits': fused_logits, 'projection': projection, 'weights': weights,
                'mask': mask, 'valid_log_weights': log_probs.masked_fill(~mask, 0),
                'expert_logits': torch.stack(logits, dim=1),
                'expert_projection': torch.stack(projections, dim=1)}


def emoe_loss(out, labels, *, balance=True, distill=True):
    """Compute per-sample means over available experts, then average samples."""
    mask, w = out['mask'], out['weights']
    if labels.shape != (len(w),) or labels.dtype != torch.long or ((labels < 0) | (labels > 3)).any():
        raise ValueError('Expected int64 labels [B] with classes 0..3')
    count = mask.sum(1)
    labels_per_expert = labels[:, None].expand_as(mask)
    expert_errors = torch.zeros_like(w)
    expert_errors[mask] = F.cross_entropy(out['expert_logits'][mask], labels_per_expert[mask],
                                           reduction='none')
    fused_ce = F.cross_entropy(out['logits'], labels)
    expert_ce = (expert_errors.sum(1) / count).mean()
    importance = mask / (expert_errors.detach() + 0.1)
    target = importance / importance.sum(1, keepdim=True)
    similarity = ((w - target).square().sum(1) / count).mean()
    entropy = (count * (w * out['valid_log_weights']).sum(1)).mean()
    teacher = (w.unsqueeze(-1) * out['expert_projection']).sum(1).detach()
    distillation = F.mse_loss(out['projection'].softmax(-1), teacher.softmax(-1))
    total = fused_ce + expert_ce
    if balance:
        total = total + 0.1 * (entropy + 0.1 * similarity)
    if distill:
        total = total + 0.1 * distillation
    return {'total': total, 'fused_ce': fused_ce, 'expert_ce': expert_ce, 'entropy': entropy,
            'similarity': similarity, 'distill': distillation}
