"""作者源码直接一致性实验；只用训练样本，不生成论文性能结论。"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cmose_author_compat import (PIN, REFERENCE, SourceCompatibleRanker,
                                 load_author_classes, source_multi_margin_loss,
                                 verify_reference)
from cmose_mocorank import multi_margin_loss
from cmose_visual import VisualModel, load_numbered, normalize_inputs

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def max_error(left, right):
    if not left.numel():
        return 0.0
    return float((left.detach().to(torch.float64) - right.detach().to(torch.float64)).abs().max())


def loss_audit():
    author_loss, _ = load_author_classes()
    rows = []
    for dtype in (torch.float32, torch.float64):
        for case in ('all_gaps', 'same_class', 'only_gap1', 'only_gap2', 'only_gap3',
                     'zero_vectors', 'tiny_vectors', 'opposite_vectors'):
            torch.manual_seed(37)
            labels, plabels = torch.arange(4), torch.tensor([0, 0, 1, 2, 3])
            scores = torch.tensor([-.3, .2, .4, -.1], dtype=dtype, requires_grad=True)
            pscores = torch.tensor([.2, -.1, .3, -.2, .5], dtype=dtype)
            emb = torch.randn(4, 6, dtype=dtype, requires_grad=True)
            pemb = torch.randn(5, 6, dtype=dtype)
            if case == 'same_class':
                labels.zero_(); plabels.zero_()
            if case.startswith('only_gap'):
                labels.fill_(int(case[-1])); plabels.zero_()
            if case == 'zero_vectors':
                emb = torch.zeros_like(emb, requires_grad=True); pemb.zero_()
            if case == 'tiny_vectors':
                emb = (emb.detach() * 1e-10).requires_grad_(); pemb *= 1e-10
            if case == 'opposite_vectors':
                emb = torch.ones_like(emb, requires_grad=True); pemb.fill_(-1)
            args = (scores, labels, emb, pscores, plabels, pemb)
            author = author_loss(tol=.5, flexible_margin=True, CUDA='cpu')(
                pscores[None], plabels, pemb, scores[:, None], labels, emb)
            compatible = source_multi_margin_loss(*args)
            grouped = multi_margin_loss(*args, reduction='gap_mean_sum')
            pair = multi_margin_loss(*args, reduction='pair_mean')
            grad_a, emb_a = torch.autograd.grad(author, (scores, emb), allow_unused=True)
            grad_c, emb_c = torch.autograd.grad(compatible, (scores, emb), allow_unused=True)
            torch.testing.assert_close(author, compatible, rtol=0, atol=0)
            torch.testing.assert_close(grad_a, grad_c, rtol=0, atol=0)
            if emb_a is not None or emb_c is not None:
                raise AssertionError('Detached margin unexpectedly differentiates embeddings')
            rows.append({'case': case, 'dtype': str(dtype), 'author_loss': float(author.detach()),
                         'compatible_loss': float(compatible.detach()),
                         'old_grouped_loss': float(grouped.detach()), 'old_pair_loss': float(pair.detach()),
                         'loss_max_abs_error': max_error(author, compatible),
                         'score_gradient_max_abs_error': max_error(grad_a, grad_c),
                         'author_score_gradient': grad_a.tolist(), 'margin_embedding_gradient': None,
                         'gap_counts': torch.bincount((labels[:, None]-plabels).abs().flatten(), minlength=4).tolist()})
    return rows


class ControlledBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 128)
        self.bn = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(.3)
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        feature = self.dropout(self.bn(self.linear(x)))
        return torch.tanh(self.head(feature)), feature


def predictor_pair(base):
    _, author_class = load_author_classes(lambda *args: copy.deepcopy(base))
    state = torch.get_rng_state()
    author = author_class('ResnetTCN', 'mocorank', CUDA='cpu', labels=[0, 1, 2, 3])
    torch.set_rng_state(state)
    compatible = SourceCompatibleRanker(copy.deepcopy(base), embedding_dim=128)
    return author, compatible


def compare_states(author, compatible):
    a, b = author.state_dict(), compatible.state_dict()
    if set(a) != set(b):
        raise AssertionError('State keys differ')
    errors = {name: max_error(a[name], b[name]) for name in a}
    if max(errors.values()) != 0:
        raise AssertionError(f'State mismatch: {errors}')
    return max(errors.values())


def controlled_state_audit():
    torch.manual_seed(64)
    author, compat = predictor_pair(ControlledBackbone())
    rows = [{'case': 'initial_pool_and_parameters', 'state_max_abs_error': compare_states(author, compat),
             'key_train': author.model_k.training, 'pool_class_counts': torch.bincount(author.queue_label).tolist(),
             'initial_pool_embedding_nonzero': int(torch.count_nonzero(author.queue_lstm))}]
    for model in (author, compat):
        with torch.no_grad():
            for p in model.model_q.parameters():
                p.add_(.5)
            model.model_q.bn.running_mean.fill_(9)
        model._momentum_update_key_encoder()
    rows.append({'case': 'parameter_only_ema', 'state_max_abs_error': compare_states(author, compat),
                 'key_bn_running_mean': author.model_k.bn.running_mean.tolist(),
                 'query_bn_running_mean': author.model_q.bn.running_mean.tolist()})
    for model in (author, compat):
        model.eval(); model.train()
    rows.append({'case': 'main_eval_then_train', 'state_max_abs_error': compare_states(author, compat),
                 'author_key_train': author.model_k.training, 'compatible_key_train': compat.model_k.training})
    for n in (256,)*9 + (3, 1):
        before = int(author.queue_ptr)
        for model in (author, compat):
            model._dequeue_and_enqueue_queue(torch.zeros(n, 1), torch.zeros(n, 128), torch.arange(n)%4)
        rows.append({'case': 'queue_enqueue', 'batch_size': n, 'pointer_before': before,
                     'pointer_after': int(author.queue_ptr), 'state_max_abs_error': compare_states(author, compat),
                     'skipped': bool(2048 % n)})
    # Original code can fail even for divisible batches when batch sizes change.
    failures = []
    for model in predictor_pair(ControlledBackbone()):
        for n in (256, 1024):
            model._dequeue_and_enqueue_queue(torch.zeros(n, 1), torch.zeros(n, 128), torch.zeros(n, dtype=torch.long))
        try:
            model._dequeue_and_enqueue_queue(torch.zeros(1024, 1), torch.zeros(1024, 128), torch.zeros(1024, dtype=torch.long))
        except RuntimeError as error:
            failures.append(type(error).__name__)
    if failures != ['RuntimeError', 'RuntimeError']:
        raise AssertionError('Source boundary failure changed')
    rows.append({'case': 'mixed_divisors_cross_boundary', 'author_and_compatible_errors': failures})
    return rows


def history_audit():
    manifest = json.loads((REFERENCE / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for snapshot in manifest['snapshots']:
        classes, hits = {}, []
        for item in snapshot['files']:
            path = REFERENCE / snapshot['commit'] / item['path']
            if sha(path) != item['sha256']:
                raise ValueError('Modified historical snapshot')
            if path.suffix == '.py':
                content = path.read_text(encoding='utf-8-sig')
                classes[item['path']] = [n.name for n in ast.walk(ast.parse(content)) if isinstance(n, ast.ClassDef)]
                hits += [{'file': item['path'], 'line': i, 'text': text.strip()} for i, text in enumerate(content.splitlines(), 1)
                         if re.search(r'openface|i3d|attention|secondFeature', text, flags=re.I)]
        paths = [x['path'] for x in snapshot['files']]
        rows.append({'commit': snapshot['commit'], 'file_count': len(paths), 'classes_by_file': classes,
                     'target_keyword_hits': hits, 'label_split_present': 'label_split.csv' in paths,
                     'tcn_module_present': any(p.lower() in ('tcn.py', 'tcn/__init__.py') for p in paths)})
    return rows


class VisualAuditBackbone(nn.Module):
    """Pack tensors only to cross original training_step's x.to(device) API."""
    def __init__(self, model_config, chunks):
        super().__init__()
        self.visual = VisualModel(model_config, head='score')
        self.chunks = chunks

    def forward(self, packed):
        n = self.chunks * 147
        scores, features, _ = self.visual(packed[:, :n].reshape(-1, 147, self.chunks),
                                          packed[:, n:n+1024], packed[:, n+1024:].bool())
        return scores[:, None], features


def real_batch_audit():
    cache = ROOT / 'data/cmose_cache/visual_v1'
    metadata = json.loads((cache / 'metadata.json').read_text(encoding='utf-8'))
    prepare = load_numbered('06_prepare_cmose_visual.py', 'prepare06_author_audit')
    prepare.validate_cache(cache, metadata)
    if metadata['fingerprints']['cmose_visual.py'] != sha(ROOT / 'cmose_visual.py'):
        raise ValueError('Backbone differs from cache version')
    names = ('chunks', 'chunk_valid_counts', 'i3d', 'labels', 'split_codes',
             'indices_full_csv_overlap_filtered_joint_visual')
    arrays = {name: np.load(cache / (name+'.npy'), mmap_mode='r', allow_pickle=False) for name in names}
    indices = arrays[names[-1]]
    train = indices[arrays['split_codes'][indices] == 0]
    chosen = np.concatenate([train[arrays['labels'][train] == c][:8] for c in range(4)])
    if len(chosen) != 32 or not np.all(arrays['split_codes'][chosen] == 0):
        raise ValueError('Expected 32 training examples')
    preprocessing_path = ROOT / 'results/cmose_joint_training_v2/preprocessing.json'
    preprocessing = json.loads(preprocessing_path.read_text(encoding='utf-8'))
    if preprocessing['fit_scope'] != 'joint_training_only' or preprocessing['fit_count'] != len(train):
        raise ValueError('Unexpected normalization fit scope')
    if preprocessing['train_indices_sha256'] != hashlib.sha256(train.tobytes()).hexdigest():
        raise ValueError('Normalization training indices differ')
    mask = arrays['chunk_valid_counts'][chosen] > 0
    chunks, low = normalize_inputs(arrays['chunks'][chosen], mask, arrays['i3d'][chosen], preprocessing['visual'])
    x = torch.from_numpy(np.concatenate([chunks.reshape(32, -1), low, mask.astype(np.float32)], axis=1))
    labels = torch.from_numpy(np.array(arrays['labels'][chosen]))
    torch.manual_seed(42)
    author, compat = predictor_pair(VisualAuditBackbone(metadata['config']['model'], chunks.shape[-1]))
    compare_states(author, compat)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=.001) for m in (author, compat)]
    rows = []
    for step in range(3):
        rng = torch.get_rng_state()
        losses, grads = [], []
        for model, optimizer in zip((author, compat), optimizers):
            torch.set_rng_state(rng)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.training_step(x, labels, None)
            pointer_before_backward = int(model.queue_ptr)
            loss.backward()
            if any(p.grad is not None for p in model.model_k.parameters()):
                raise AssertionError('Key has gradients')
            gradients = [p.grad.detach().clone() for p in model.model_q.parameters()]
            if not all(torch.isfinite(g).all() for g in gradients):
                raise AssertionError('Nonfinite online gradients')
            losses.append(loss.detach()); grads.append(gradients)
            optimizer.step()
        torch.testing.assert_close(*losses, rtol=0, atol=0)
        error = max(max_error(a, b) for a, b in zip(*grads))
        if error:
            raise AssertionError('Online gradient differs')
        rows.append({'step': step+1, 'author_loss': float(losses[0]), 'compatible_loss': float(losses[1]),
                     'online_gradient_max_abs_error': error, 'state_max_abs_error': compare_states(author, compat),
                     'key_train': author.model_k.training, 'key_has_gradient': False,
                     'pointer_before_backward': pointer_before_backward,
                     'online_gradient_norm': float(sum(g.square().sum() for g in grads[0]).sqrt())})
        if step == 0:
            for model in (author, compat):
                model.eval(); model.train()
    with (cache / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        manifest = list(csv.DictReader(f))
    return {'scope': 'mechanism_audit_with_local_reconstructed_backbone', 'steps': rows,
            'mode_transition': 'simulate_first_validation_eval_then_train_after_step1_not_real_epochs',
            'train_count': len(train), 'sample_indices': chosen.tolist(),
            'sample_ids': [manifest[int(i)]['sample_id'] for i in chosen],
            'label_counts': torch.bincount(labels).tolist(), 'model': metadata['config']['model'],
            'chunks': chunks.shape[-1], 'preprocessing_sha256': sha(preprocessing_path),
            'cache_metadata_sha256': sha(cache / 'metadata.json'), 'source_splits': ['train'],
            'artificial_pool_entries': 2048, 'validation_inference_count': 0, 'test_inference_count': 0,
            'paper_performance_reproduced': False}


def run(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Output already exists; choose a new directory to preserve the audit')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    reference_files = verify_reference()
    print('[1/4] Direct author MultiMarginLoss vs old/compatible losses', flush=True)
    losses = loss_audit()
    print('[2/4] Original predictor EMA, modes and queue transitions', flush=True)
    states = controlled_state_audit()
    print('[3/4] Inspect all six public history snapshots', flush=True)
    history = history_audit()
    print('[4/4] Three paired optimizer steps on 32 training examples', flush=True)
    real = real_batch_audit()
    report = {'status': 'complete', 'scope': 'author_source_behavior_audit_not_paper_performance',
              'reference_commit': PIN, 'reference_files_sha256': reference_files,
              'torch_version': torch.__version__, 'device': 'cpu',
              'fingerprints': {name: sha(ROOT / name) for name in
                               ('11_audit_cmose_author.py', 'cmose_author_compat.py', 'cmose_mocorank.py', 'cmose_visual.py')},
              'loss_comparisons': losses, 'state_comparisons': states,
              'history_inspection': history, 'real_training_batch': real,
              'remaining_blockers': ['OpenFace/I3D backbone code and full hyperparameters',
                                     'data version / 12193 vs 12197 / missing feature policy',
                                     'author clarification of paper vs public main.py protocol']}
    output.mkdir(parents=True)
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (output / 'loss_comparisons.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(losses[0]))
        writer.writeheader(); writer.writerows(losses)
    print('Saved', output / 'report.json', flush=True)
    for row in real['steps']:
        print(row, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/cmose_author_audit_v1')
    run(parser.parse_args().output_dir)
