"""Bounded CPU acceptance check of EMOE on the frozen group-disjoint train split."""
import argparse
import importlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from cmose_audio_text import AudioTextCache, sha256
from cmose_emoe import CMOSEEMOE, emoe_loss
from cmose_training_io import save_json_atomic

inputs = importlib.import_module('18_prepare_baseline_inputs')
pilot = importlib.import_module('19_train_cmose_colab')
ROOT = Path(__file__).resolve().parent
PROTOCOL = 'cmose_group_disjoint'


def read_train_batch():
    manifest = inputs.PROTOCOL / (PROTOCOL + '.csv')
    frozen = json.loads((inputs.PROTOCOL / 'frozen.json').read_text(encoding='utf-8'))
    scaler_path = inputs.OUTPUT / (PROTOCOL + '_scaler.json')
    baseline = json.loads((inputs.OUTPUT / 'cmose_report.json').read_text(encoding='utf-8'))
    if sha256(manifest) != frozen['outputs'][manifest.name] or sha256(scaler_path) != baseline[PROTOCOL]['scaler_sha256']:
        raise ValueError('Frozen group manifest or cached training scaler changed')
    rows = inputs.rows(PROTOCOL, 'train')
    scaler = json.loads(scaler_path.read_text(encoding='utf-8'))
    if scaler['train_indices'] != [int(r['cache_index']) for r in rows] or scaler['audio_fit_count'] != 1934:
        raise ValueError('Wrong scaler population')
    selected = []
    for label in range(4):
        for mask_value in ('False', 'True'):
            selected.append(next(r for r in rows if int(r['label_id']) == label
                                 and r['audio_mask'] == r['text_mask'] == mask_value))
    audio_only_context = [r for r in rows if r['audio_mask'] == 'True' and r['text_mask'] == 'False']
    if len(audio_only_context) != 1:
        raise ValueError('Expected the single V+A training case')
    selected.extend(audio_only_context)
    cache_path = ROOT / 'data/cmose_cache'
    cache = AudioTextCache(cache_path / 'audio_text_v1', cache_path / 'visual_v1')
    ac6 = np.load(cache.root / 'ac6_released.npy', mmap_mode='r', allow_pickle=False)
    batch = inputs.cmose_batch(cache, ac6, selected, scaler)
    for key in ('audio_mask', 'text_mask'):
        assert batch[key].tolist() == [r[key] == 'True' for r in selected]
    sources = {str(p.relative_to(ROOT)): sha256(p) for p in (
        manifest, scaler_path, cache.root/'metadata.json', cache.visual/'metadata.json',
        ROOT/'26_check_cmose_emoe.py', ROOT/'cmose_emoe.py', ROOT/'cmose_visual.py',
        ROOT/'cmose_audio_text.py', Path(inputs.__file__))}
    ids = [{k: row[k] for k in ('sample_id', 'label_id', 'modality_state')} for row in selected]
    return batch, ids, sources


def check_masks(model, x, y):
    model.eval()
    with torch.no_grad():
        ref = model(x)
    altered = dict(x)
    for key in ('audio', 'text'):
        altered[key] = x[key].masked_fill(~x[key + '_mask'][:, None], float('nan')).requires_grad_()
    out = model(altered)
    for key in ref:
        assert torch.equal(ref[key], out[key]), key
    terms = emoe_loss(out, y)
    reference_terms = emoe_loss(ref, y)
    for key in terms:
        assert torch.equal(terms[key], reference_terms[key]), key
    w = out['weights']
    torch.testing.assert_close(w.sum(1), torch.ones_like(y, dtype=w.dtype))
    assert w[~out['mask']].count_nonzero() == 0
    assert out['logits'].shape == (len(y), 4)
    isolated = dict(out, projection=out['projection'].detach().requires_grad_())
    teacher_grads = torch.autograd.grad(emoe_loss(isolated, y)['distill'],
                                        (w, out['expert_projection']), allow_unused=True)
    assert teacher_grads == (None, None)
    target_grad, route_grad = torch.autograd.grad(terms['similarity'], (out['expert_logits'], w),
                                                  allow_unused=True, retain_graph=True)
    assert target_grad is None and route_grad.abs().sum() > 0
    terms['total'].backward()
    for key in ('audio', 'text'):
        grad = altered[key].grad
        assert grad.isfinite().all() and grad[~x[key + '_mask']].count_nonzero() == 0
        assert grad[x[key + '_mask']].abs().sum() > 0
    return {key: value.item() for key, value in terms.items()}


def update(model, optimizer, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    terms = emoe_loss(model(x), y)
    assert all(v.isfinite().item() for v in terms.values())
    terms['total'].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
    assert any(g.count_nonzero() for g in grads)
    optimizer.step()
    return {key: value.item() for key, value in terms.items()}


def check_resume(model, x, y, output_dir):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    first = update(model, optimizer, {k: v[:-1] for k, v in x.items()}, y[:-1])
    tail = {k: v[-1:] for k, v in x.items()}
    with tempfile.TemporaryDirectory(dir=output_dir) as folder:
        path = Path(folder) / 'after_first_update.pt'
        pilot.atomic_checkpoint(path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                                       'cpu_rng': torch.get_rng_state(), 'next_row': len(y) - 1})
        second = update(model, optimizer, tail, y[-1:])
        restored = CMOSEEMOE()
        other = torch.optim.AdamW(restored.parameters(), lr=0.001, weight_decay=0.001)
        state = torch.load(path, map_location='cpu', weights_only=True)
        restored.load_state_dict(state['model'])
        other.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        idx = state['next_row']
        replay = update(restored, other, {k: v[idx:] for k, v in x.items()}, y[idx:])
    assert second == replay
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name]), name
    for parameter, counterpart in zip(model.parameters(), restored.parameters()):
        for key, value in optimizer.state[parameter].items():
            assert torch.equal(value, other.state[counterpart][key]), key
    with torch.no_grad():
        a, b = model.eval()(x), restored.eval()(x)
        assert torch.equal(a['logits'], b['logits']) and torch.equal(a['weights'], b['weights'])
    return {'batch_sizes': [len(y)-1, 1], 'first_update': first, 'next_update': second,
            'replayed_next_update_exact': True, 'model_optimizer_logits_and_weights_exact': True}


def main():
    if not __debug__:
        raise RuntimeError('Run without Python optimization so acceptance assertions are active')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/cmose_emoe_local_v1/acceptance.json')
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    batch, samples, sources = read_train_batch()
    labels = batch.pop('labels')
    model = CMOSEEMOE()
    natural_terms = check_masks(model, batch, labels)
    controlled = dict(batch)
    controlled['audio_mask'] = batch['audio_mask'].clone()
    idx = int(torch.where(batch['audio_mask'] & batch['text_mask'])[0][0])
    controlled['audio_mask'][idx] = False
    check_masks(model, controlled, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    resume = check_resume(model, batch, labels, args.output.parent)
    report = {'status': 'passed', 'scope': 'CPU engineering check, train samples only',
              'protocol': PROTOCOL, 'seed': 42, 'torch': str(torch.__version__),
              'upstream_commit': 'c4759c748105e18354cd9082b1d8c6d310f1f9d8',
              'source_sha256': sources, 'train_samples': samples,
              'controlled_VT_from_VAT': samples[idx]['sample_id'],
              'mask_placeholder_and_gradient_checks': 'passed for natural and controlled batches',
              'teacher_weight_and_feature_gradients_isolated': True, 'importance_target_detached': True,
              'natural_expert_support_VAT': [len(labels), int(batch['audio_mask'].sum()), int(batch['text_mask'].sum())],
              'initial_losses_natural': natural_terms, 'resume': resume}
    save_json_atomic(args.output, report)
    print(f'PASS: {len(labels)} train samples, controlled V+T, exact CPU recovery. {args.output}')


if __name__ == '__main__':
    main()
