"""Independent visual experts and the fixed low-engagement pilot estimands."""
import copy
import importlib

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from data_protocol import classification_metrics

MODELS = ('coupled', 'i3d', 'openface')


class IndependentExpert(nn.Module):
    def __init__(self, reference, name, seed):
        super().__init__()
        self.name = name
        if name == 'i3d':
            self.projection = copy.deepcopy(reference.visual.i3d_projection)
        elif name == 'openface':
            self.tcn = copy.deepcopy(reference.visual.tcn)
        else:
            raise ValueError('Unknown independent expert')
        with torch.random.fork_rng(devices=[]):
            # A CPU-local generator avoids reseeding CUDA dropout streams.
            local = torch.Generator(device='cpu').manual_seed(seed + (1001 if name == 'i3d' else 1002))
            torch.set_rng_state(local.get_state())
            self.head = nn.Linear(64, 4)

    def forward(self, data):
        if self.name == 'i3d':
            return self.head(self.projection(data['i3d']))
        mask = data['chunk_mask']
        x = data['chunks']
        if mask.dtype != torch.bool or x.ndim != 3 or x.shape[1] != 147 or mask.shape != (len(x), x.shape[2]) or not mask.any(1).all():
            raise ValueError('Expected [N,147,T] and nonempty bool masks')
        h = self.tcn(x.masked_fill(~mask[:, None, :], 0))
        pooled = h.masked_fill(~mask[:, None, :], 0).sum(2) / mask.sum(1, keepdim=True)
        return self.head(pooled)


def make_model(seed, name):
    if name not in MODELS:
        raise ValueError('Unknown model')
    torch.manual_seed(seed)
    inputs = importlib.import_module('18_prepare_baseline_inputs')
    reference = inputs.CMOSEPilot(dict(hidden_dim=64, levels=3, kernel_size=3, dropout=.2), 'visual')
    return reference if name == 'coupled' else IndependentExpert(reference, name, seed)


def probabilities(record):
    if 'probabilities' in record:
        p = np.asarray(record['probabilities'], dtype=np.float64)
        if p.shape != (4,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1, rtol=0, atol=1e-10):
            raise ValueError('Invalid four-class probabilities')
        return p
    z = np.asarray(record['logits'], dtype=np.float64)
    if z.shape != (4,) or not np.isfinite(z).all():
        raise ValueError('Invalid four-class logits')
    p = np.exp(z-z.max())
    return p / p.sum()


def validate_records(records):
    if not records or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Nonempty unique prediction IDs required')
    for r in records:
        if type(r['target']) is not int or r['target'] not in range(4):
            raise ValueError('Invalid target')
        if type(r['prediction']) is not int or r['prediction'] != int(probabilities(r).argmax()):
            raise ValueError('Four-class prediction differs')


def fuse(first, second):
    validate_records(first); validate_records(second)
    if len(first) != len(second):
        raise ValueError('Expert population differs')
    result = []
    for a, b in zip(first, second):
        if any(a[k] != b[k] for k in ('sample_id', 'target', 'mask', 'modality_state')):
            raise ValueError('Expert IDs/labels/slice metadata differ')
        p = (probabilities(a) + probabilities(b)) / 2
        result.append(dict(sample_id=a['sample_id'], target=a['target'], prediction=int(p.argmax()),
                           probabilities=p.tolist(), mask=a['mask'], modality_state=a['modality_state']))
    return result


def score(records):
    validate_records(records)
    y = np.array([r['target'] for r in records]); low = y < 2
    p = np.array([probabilities(r)[:2].sum() for r in records]); predicted = p >= .5
    tp = int((low & predicted).sum()); fp = int((~low & predicted).sum())
    fn = int((low & ~predicted).sum()); tn = int((~low & ~predicted).sum())
    npos = int(low.sum()); nneg = len(y)-npos
    return dict(four_class=classification_metrics(y, [r['prediction'] for r in records]),
        low=dict(n=len(y), positive=npos, negative=nneg,
                 ap=float(average_precision_score(low, p)) if npos and nneg else None,
                 precision=tp/(tp+fp) if tp+fp else (0. if npos else None),
                 recall=tp/npos if npos else None,
                 f1=2*tp/(2*tp+fp+fn) if npos else None,
                 tp=tp, fp=fp, fn=fn, tn=tn, threshold=.5,
                 confusion_matrix_true_rows=[[tn, fp], [fn, tp]]),
        hd_low_recall=float(predicted[y == 0].mean()) if (y == 0).any() else None,
        hd_four_class_recall=float(np.mean([r['prediction'] == 0 for r in records if r['target'] == 0])) if (y == 0).any() else None)


def metrics(records, boundaries=None):
    def subset(rows):return score(rows) if rows else None
    result = dict(overall=score(records), V=subset([r for r in records if not any(r['mask'][1:])]),
                  VAT=subset([r for r in records if all(r['mask'])]),
                  by_modality_state={s:subset([r for r in records if r['modality_state'] == s])
                                     for s in sorted({r['modality_state'] for r in records})})
    if boundaries is not None:
        result['by_rating_boundary'] = {s:subset([r for r in records if boundaries[r['sample_id']] == s])
            for s in ('strict_majority', 'tie', 'opposite_majority', 'no_aligned_votes')}
    return result


def best_epoch(history):
    values = [r['metrics']['overall']['low']['ap'] for r in history]
    if not values or any(v is None or not np.isfinite(v) for v in values):
        raise ValueError('Selection requires defined low AP')
    return max(range(len(values)), key=lambda i:values[i]) + 1
