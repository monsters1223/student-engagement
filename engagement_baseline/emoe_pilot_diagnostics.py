"""Validation diagnostics for the four-class CMOSE pilot, in expert order V, A, T."""
import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np

from data_protocol import classification_metrics


EXPERTS = ('V', 'A', 'T')
MASK_NAMES = {
    (True, False, False): 'V',
    (True, True, False): 'V+A',
    (True, False, True): 'V+T',
    (True, True, True): 'V+A+T',
}
SATURATION_THRESHOLD = 0.95


def _class_id(value, field, sid):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 3:
        raise ValueError(f'{sid}: {field} must be an integer class ID in 0..3')
    return int(value)


def _triplet(record, field, sid):
    value = record.get(field)
    if (not isinstance(value, (Sequence, np.ndarray)) or isinstance(value, (str, bytes))
            or (isinstance(value, np.ndarray) and value.ndim != 1) or len(value) != 3):
        raise ValueError(f'{sid}: {field} must have three entries in V, A, T order')
    return tuple(value)


def _validated_records(records):
    rows = []
    seen = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError('Expected a prediction record with named fields')
        sid = record.get('sample_id')
        if not isinstance(sid, str) or not sid.strip() or sid in seen:
            raise ValueError(f'Expected a nonempty unique sample_id, received {sid!r}')
        seen.add(sid)
        state = record.get('modality_state')
        if not isinstance(state, str) or not state.strip():
            raise ValueError(f'{sid}: modality_state must be a nonempty string')
        target = _class_id(record.get('target'), 'target', sid)
        prediction = _class_id(record.get('prediction'), 'prediction', sid)
        mask = _triplet(record, 'mask', sid)
        if any(not isinstance(x, (bool, np.bool_)) for x in mask) or not mask[0]:
            raise ValueError(f'{sid}: expected a boolean V, A, T mask with V present')
        weights = _triplet(record, 'weights', sid)
        experts = _triplet(record, 'expert_predictions', sid)
        for name, present, weight, expert in zip(EXPERTS, mask, weights, experts):
            if (isinstance(weight, bool) or not isinstance(weight, Real)
                    or not math.isfinite(weight) or not 0 <= weight <= 1):
                raise ValueError(f'{sid}: invalid {name} weight {weight!r}')
            if present:
                _class_id(expert, f'{name} expert prediction', sid)
            elif weight != 0 or expert is not None:
                raise ValueError(f'{sid}: masked {name} needs zero weight and null prediction')
        if not math.isclose(math.fsum(weights), 1, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f'{sid}: weights must sum to 1')
        rows.append(dict(target=target, prediction=prediction, modality_state=state,
                         mask=mask, weights=tuple(map(float, weights)), expert_predictions=experts))
    return rows


def _metrics(rows, expert=None):
    if expert is None:
        predictions = [r['prediction'] for r in rows]
    else:
        rows = [r for r in rows if r['mask'][expert]]
        predictions = [r['expert_predictions'][expert] for r in rows]
    if rows:
        return classification_metrics([r['target'] for r in rows], predictions)
    return None


def _by_true_class(rows, summarize):
    return {str(label): summarize([r for r in rows if r['target'] == label])
            for label in range(4)}


def _paired_counts(rows):
    if not rows:
        return None
    counts = {'n': len(rows), 'gained': 0, 'lost': 0, 'both_correct': 0, 'both_wrong': 0}
    outcomes = {(True, True): 'both_correct', (True, False): 'gained',
                (False, True): 'lost', (False, False): 'both_wrong'}
    for r in rows:
        fused_correct = r['prediction'] == r['target']
        visual_correct = r['expert_predictions'][0] == r['target']
        counts[outcomes[fused_correct, visual_correct]] += 1
    return counts


def _paired(rows):
    counts = _paired_counts(rows)
    if counts:
        counts['by_true_class'] = _by_true_class(rows, _paired_counts)
    return counts


def _routing(rows):
    if not rows:
        return None
    n = len(rows)
    entropy = [-math.fsum(w * math.log(w) for w in r['weights'] if w > 0) for r in rows]
    normalized = [h / math.log(sum(r['mask'])) for h, r in zip(entropy, rows)]
    saturated = sum(max(r['weights']) >= SATURATION_THRESHOLD for r in rows)
    return {
        'n': n,
        'mean_weights': {name: math.fsum(r['weights'][i] for r in rows) / n
                         for i, name in enumerate(EXPERTS)},
        'mean_entropy_nats': math.fsum(entropy) / n,
        'mean_normalized_entropy': math.fsum(normalized) / n,
        'saturation_count': saturated,
        'saturation_fraction': saturated / n,
    }


def summarize_predictions(records):
    """Summarize one mode on its validation rows. Empty subgroups have null metrics.

    A gained row is correct under fusion and incorrect under the same run's visual
    expert. A lost row is the reverse. This expert shares the trained visual encoder.
    Comparison against a separately trained visual baseline requires its predictions.
    Routing summaries average sample weights (including masked zeros) only when at
    least two experts were available. Normalized entropy divides by log(K) per row.
    """
    rows = _validated_records(records)
    by_mask = {name: [] for name in MASK_NAMES.values()}
    by_state = {'no_speech_marked': [], 'metadata_unknown': []}
    for r in rows:
        by_mask[MASK_NAMES[r['mask']]].append(r)
        by_state.setdefault(r['modality_state'], []).append(r)
    multimodal = [r for r in rows if sum(r['mask']) >= 2]
    return {
        'overall': _metrics(rows),
        'by_mask': {name: _metrics(group) for name, group in by_mask.items()},
        'by_modality_state': {state: _metrics(group) for state, group in by_state.items()},
        'multimodal': _metrics(multimodal),
        'experts': {name: _metrics(rows, i) for i, name in enumerate(EXPERTS)},
        'multimodal_experts': {name: _metrics(multimodal, i) for i, name in enumerate(EXPERTS)},
        'paired_vs_visual_expert': {
            'all': _paired(rows),
            'multimodal': _paired(multimodal),
            'by_mask': {name: _paired(group) for name, group in by_mask.items()},
        },
        'routing_multimodal': {
            'saturation_threshold': SATURATION_THRESHOLD,
            'overall': _routing(multimodal),
            'by_true_class': _by_true_class(multimodal, _routing),
            'by_mask': {name: _routing(group) for name, group in by_mask.items() if name != 'V'},
        },
    }
