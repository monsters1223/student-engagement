"""Single-seed trainer with explicit paper/code/local provenance, no test API."""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cmose_author_compat import SourceCompatibleRanker
from cmose_joint_training import (atomic_torch_save, check_artifacts, file_record,
                                  seed_all)
from cmose_training_io import save_json_atomic, write_csv
from cmose_visual import VisualModel


class VisualAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.visual = VisualModel(config['model'], 'score')
        if self.visual.backbone.output_dim != 128:
            raise ValueError('This audit requires the pinned 128-dimensional queue interface')

    def forward(self, inputs):
        scores, embeddings, _ = self.visual(*inputs)
        return scores[:, None], embeddings


def author_metrics(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 1 or scores.shape != labels.shape or not len(labels):
        raise ValueError('Expected nonempty labels and scores vectors')
    if not np.isfinite(scores).all() or not np.isin(labels, np.arange(4)).all():
        raise ValueError('Invalid scores or labels')
    counts = np.bincount(labels.astype(np.int64), minlength=4)
    if (counts == 0).any():
        raise ValueError('Author AvgAcc requires all four classes in validation')
    matrix = np.stack([np.histogram(scores[labels == c], bins=(-1., -.5, 0., .5, 1.))[0]
                       for c in range(4)])
    return {'accuracy': float(np.trace(matrix)/len(labels)),
            'avgacc': float(np.mean(matrix.diagonal()/counts)),
            'confusion_matrix': matrix.tolist(), 'class_counts': counts.tolist(),
            'sample_count': len(labels), 'out_of_range_count': int(len(labels)-matrix.sum())}


def better_validation(metrics, best):
    return (metrics['accuracy'], metrics['avgacc']) > (best['accuracy'], best['avgacc'])


def evaluate(online, partition, batch_size):
    scores = []
    online.eval()
    with torch.inference_mode():
        for start in range(0, len(partition['labels']), batch_size):
            inputs = tuple(x[start:start+batch_size] for x in partition['visual'])
            scores.append(online(inputs)[0][:, 0].cpu().numpy().copy())
    return author_metrics(partition['labels'].numpy(), np.concatenate(scores))


def read_resume(directory, fingerprints):
    directory = Path(directory)
    pointer = directory/'resume.json'
    if not pointer.exists():
        return None
    record = json.loads(pointer.read_text(encoding='utf-8'))
    check_artifacts(directory, {record['file']: record['record']})
    state = torch.load(directory/record['file'], map_location='cpu', weights_only=False)
    if state['fingerprints'] != fingerprints:
        raise ValueError('Resume configuration, source or inputs differ')
    return state


def validate_config(config):
    if config['optimizer'] != 'AdamW' or config['device'] != 'cpu' or config['early_stopping'] is not False:
        raise ValueError('Only CPU AdamW without early stopping is supported')
    if config['selection'] != 'validation_accuracy_then_avgacc' or config['scheduler'] != 'cosine_epoch_step_tmax_max_epochs':
        raise ValueError('Unsupported selection or scheduler')
    for key in ('max_epochs', 'batch_size', 'validation_interval', 'num_threads'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError('Invalid '+key)
    if config['max_epochs'] % config['validation_interval']:
        raise ValueError('Final epoch must be a planned validation epoch')
    if not 0 < config['learning_rate'] or not 0 <= config['min_learning_rate'] <= config['learning_rate'] or config['weight_decay'] < 0:
        raise ValueError('Invalid optimizer settings')


def _pilot_report(state, directory, train_count, validation_count):
    # Repair the same resume/CSV interruption window when the pilot budget is met.
    write_csv(directory/'training_history.csv', state['history'], list(state['history'][0]))
    report = {'status': 'pilot_complete', 'training_complete': False,
              'scope': 'reconstructed_backbone_not_paper_performance',
              'fingerprints': state['fingerprints'], 'epochs_run': state['epoch'],
              'planned_epochs': state['config']['max_epochs'], 'history': state['history'],
              'elapsed_seconds': state['elapsed_seconds'], 'training_sample_count': train_count,
              'validation_sample_count': validation_count,
              'validation_inference_count': state['validation_inference_count'],
              'test_inference_count': 0, 'selected_model_available': state['best_epoch'] is not None,
              'resume_record': file_record(directory/'resume.json')}
    save_json_atomic(directory/'pilot.json', report)
    return report


def train_one(train, validation, config, directory, fingerprints, stop_after_epoch=None, online_factory=VisualAdapter):
    """The pilot budget stops execution; it does not change the 1200-epoch schedule."""
    validate_config(config)
    directory = Path(directory)
    if stop_after_epoch is not None and (type(stop_after_epoch) is not int or stop_after_epoch < 1):
        raise ValueError('Invalid pilot epoch budget')
    complete = directory/'training.json'
    if complete.exists():
        report = json.loads(complete.read_text(encoding='utf-8'))
        if report['fingerprints'] != fingerprints:
            raise ValueError('Completed run provenance differs')
        check_artifacts(directory, report['artifacts'])
        read_resume(directory, fingerprints)
        return report
    if directory.exists() and any(directory.iterdir()) and not (directory/'resume.json').exists():
        raise ValueError('Nonempty run directory has no resume pointer')
    if not len(train['labels']) or not len(validation['labels']) or torch.isin(train['ids'], validation['ids']).any():
        raise ValueError('Train/validation must be nonempty and disjoint by sample ID')
    directory.mkdir(parents=True, exist_ok=True)
    seed_all(config['seed'], config['num_threads'])
    model = SourceCompatibleRanker(online_factory(config), embedding_dim=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['max_epochs'], eta_min=config['min_learning_rate'])
    generator = torch.Generator().manual_seed(config['seed'])
    loader = DataLoader(TensorDataset(*train['visual'], train['labels'], train['ids']),
                        batch_size=config['batch_size'], shuffle=True, generator=generator,
                        num_workers=0, drop_last=False)
    state = read_resume(directory, fingerprints)
    history, best_metrics, best_epoch, best_state = [], {'accuracy': 0., 'avgacc': 0.}, None, None
    first_epoch, elapsed_before, validation_inference_count = 1, 0., 0
    if state is not None:
        if state['config'] != config:
            raise ValueError('Resume config differs')
        model.load_state_dict(state['model'])
        model.train(state['modes']['outer'])
        model.model_q.train(state['modes']['query']); model.model_k.train(state['modes']['key'])
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        history, best_metrics, best_epoch, best_state = (state[k] for k in ('history', 'best_metrics', 'best_epoch', 'best_state'))
        first_epoch, elapsed_before = state['epoch']+1, state['elapsed_seconds']
        validation_inference_count = state['validation_inference_count']
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng']); generator.set_state(state['loader_rng'])
        if stop_after_epoch is not None and state['epoch'] >= stop_after_epoch:
            return _pilot_report(state, directory, len(train['labels']), len(validation['labels']))
    # No outer .train() here: original key stays eval until the first validation.
    started = time.monotonic()
    for epoch in range(first_epoch, config['max_epochs']+1):
        used_lr = optimizer.param_groups[0]['lr']
        key_train = model.model_k.training
        losses, sample_count, skipped, enqueued = [], 0, 0, 0
        for batch in loader:
            inputs, labels = tuple(batch[:-2]), batch[-2]
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.training_step(inputs, labels)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.model_q.parameters()):
                raise ValueError('Nonfinite online gradients')
            if any(p.grad is not None for p in model.model_k.parameters()):
                raise ValueError('Key encoder received gradients')
            optimizer.step()
            losses.append(float(loss.detach())); sample_count += len(labels)
            if model.queue.shape[1] % len(labels):
                skipped += len(labels)
            else:
                enqueued += len(labels)
        metrics = None
        perform_validation = epoch % config['validation_interval'] == 0
        if perform_validation:
            model.eval()
            metrics = evaluate(model.model_q, validation, config['batch_size'])
            validation_inference_count += len(validation['labels'])
            if better_validation(metrics, best_metrics):
                best_metrics, best_epoch = metrics, epoch
                best_state = copy.deepcopy(model.model_q.state_dict())
            model.train()  # Original main's post-validation transition enables key dropout.
        history.append({'epoch': epoch, 'learning_rate': used_lr,
                        'train_loss_batch_mean': sum(losses)/len(losses),
                        'training_samples': sample_count, 'optimizer_steps': len(losses),
                        'enqueued_samples': enqueued, 'skipped_enqueue_samples': skipped,
                        'queue_pointer': int(model.queue_ptr), 'key_train_during_epoch': key_train,
                        'validation_performed': perform_validation,
                        'validation_accuracy': metrics['accuracy'] if metrics else None,
                        'validation_avgacc': metrics['avgacc'] if metrics else None,
                        'best_epoch': best_epoch})
        scheduler.step()
        state = {'fingerprints': fingerprints, 'config': config, 'epoch': epoch,
                 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'history': history,
                 'best_metrics': best_metrics, 'best_epoch': best_epoch, 'best_state': best_state,
                 'modes': {'outer': model.training, 'query': model.model_q.training, 'key': model.model_k.training},
                 'validation_inference_count': validation_inference_count,
                 'elapsed_seconds': elapsed_before+time.monotonic()-started,
                 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                 'torch_rng': torch.get_rng_state(), 'loader_rng': generator.get_state()}
        name = f'last_{epoch%2}.pt'
        atomic_torch_save(directory/name, state)
        save_json_atomic(directory/'resume.json', {'file': name, 'record': file_record(directory/name)})
        write_csv(directory/'training_history.csv', history, list(history[0]))
        print(f'epoch{epoch:04d}: loss={history[-1]["train_loss_batch_mean"]:.6f}; '
              f'val={metrics}; skipped_enqueue={skipped}; elapsed={state["elapsed_seconds"]:.1f}s', flush=True)
        if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < config['max_epochs']:
            return _pilot_report(state, directory, len(train['labels']), len(validation['labels']))
    if best_state is None:
        raise ValueError('No validation checkpoint exceeded the author initial selection score')
    # The last resume pointer may have committed before CSV writing was interrupted.
    # The checkpoint history is authoritative even if no epochs remain to execute.
    write_csv(directory/'training_history.csv', history, list(history[0]))
    atomic_torch_save(directory/'best_model.pt', best_state)
    report = {'status': 'training_complete', 'scope': 'reconstructed_backbone_not_paper_performance',
              'fingerprints': fingerprints, 'best_epoch': best_epoch, 'selected_validation': best_metrics,
              'epochs_run': len(history), 'validation_inference_count': validation_inference_count,
              'test_inference_count': 0, 'elapsed_seconds': state['elapsed_seconds'],
              'artifacts': {name: file_record(directory/name) for name in
                            ('best_model.pt', 'training_history.csv', 'resume.json')}}
    save_json_atomic(complete, report)
    return report
