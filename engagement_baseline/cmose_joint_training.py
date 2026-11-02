"""联合可用协议的数据准备及仅接收train/validation的可恢复训练器。"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cmose_mocorank import MomentumRanker, balanced_initial_indices
from cmose_training_io import replace_file, retry_file_operation, save_json_atomic, write_csv
from cmose_visual import VisualModel, fit_normalization, load_numbered, normalize_inputs, scores_to_labels

prepare06 = load_numbered('06_prepare_cmose_visual.py', 'prepare06_joint_train')
baseline = load_numbered('05_train_cmose_mlp.py', 'baseline05_joint_train')
io = SimpleNamespace(read_csv=prepare06.cache04.read_csv, sha256_file=prepare06.cache04.sha256_file,
                     write_csv=write_csv, save_json_atomic=save_json_atomic)
ROOT = Path(__file__).resolve().parent


def seed_all(seed, threads):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def atomic_torch_save(path, payload):
    temporary = path.with_name(path.name + '.partial')
    def write():
        with temporary.open('wb') as stream:
            torch.save(payload, stream)
    retry_file_operation(write)
    replace_file(temporary, path)


def file_record(path):
    return {'bytes': path.stat().st_size, 'sha256': io.sha256_file(path)}


def check_artifacts(directory, records):
    for name, expected in records.items():
        if Path(name).name != name or file_record(directory / name) != {key: expected[key] for key in ('bytes', 'sha256')}:
            raise ValueError(f'实验文件损坏或缺失：{name}')


def load_joint_data(cache, openface, config):
    cache, openface = Path(cache), Path(openface)
    meta = json.loads((cache / 'metadata.json').read_text(encoding='utf-8'))
    if meta['status'] != 'complete' or config['model'] != meta['config']['model']:
        raise ValueError('视觉缓存或主干配置不匹配')
    prepare06.validate_cache(cache, meta)
    for filename in ('cmose_visual.py', '06_prepare_cmose_visual.py'):
        if io.sha256_file(ROOT / filename) != meta['fingerprints'][filename]:
            raise ValueError('缓存对应的视觉代码已经改变，不能混用版本')
    old_meta_path = openface / 'cache_metadata.json'
    if io.sha256_file(old_meta_path) != meta['fingerprints']['cache_metadata.json']:
        raise ValueError('OpenFace与联合缓存来源不同')
    old_meta = json.loads(old_meta_path.read_text(encoding='utf-8'))
    original_names = ('stats196.npy', 'labels.npy', 'split_codes.npy', 'cached_manifest.csv')
    check_artifacts(openface, {name: old_meta['files'][name] for name in original_names})
    # 原metadata中npy记录另含shape/dtype，只比较bytes和sha256。
    rows = io.read_csv(cache / 'manifest.csv')
    original_rows = io.read_csv(openface / 'cached_manifest.csv')
    n = len(rows)
    if [r['sample_id'] for r in rows] != [r['sample_id'] for r in original_rows] or len({r['sample_id'] for r in rows}) != n:
        raise ValueError('视觉与MLP样本ID/顺序不一致')
    arrays = {name: np.load(cache / (name + '.npy'), allow_pickle=False, mmap_mode='r') for name in ('chunks', 'chunk_valid_counts', 'i3d', 'labels', 'split_codes', 'joint_available')}
    shapes = {'chunks': (n, 147, meta['config']['chunks']), 'chunk_valid_counts': (n, meta['config']['chunks']), 'i3d': (n, 1024), 'labels': (n,), 'split_codes': (n,), 'joint_available': (n,)}
    if any(arrays[name].shape != shape for name, shape in shapes.items()):
        raise ValueError('缓存数组形状不一致')
    labels = baseline.valid_labels(arrays['labels'])
    if not np.array_equal(labels, np.load(openface / 'labels.npy')) or not np.array_equal(arrays['split_codes'], np.load(openface / 'split_codes.npy')):
        raise ValueError('视觉与MLP标签/划分不一致')
    for i, row in enumerate(rows):
        if int(row['cache_index']) != i or int(row['label_id']) != labels[i] or baseline.SPLIT_CODES[row['split']] != arrays['split_codes'][i]:
            raise ValueError('样本清单与缓存不一致')
    protocols = {}
    for name in config['report_protocols']:
        idx = np.load(cache / ('indices_' + name + '.npy'), allow_pickle=False)
        if idx.dtype != np.int64 or idx.ndim != 1 or len(np.unique(idx)) != len(idx) or np.any(idx < 0) or np.any(idx >= n) or not arrays['joint_available'][idx].all():
            raise ValueError('联合协议索引异常')
        protocols[name] = {split: idx[arrays['split_codes'][idx] == code] for split, code in baseline.SPLIT_CODES.items()}
        if {split: len(value) for split, value in protocols[name].items()} != meta['protocol_counts'][name]:
            raise ValueError('协议计数不一致')
    selection = protocols[config['selection_protocol']]
    if any(not np.array_equal(value['train'], selection['train']) for value in protocols.values()):
        raise ValueError('报告协议训练集合不同')
    for key in ('source_csv_sha256', 'statistics_sha256'):
        groups = [{rows[int(i)][key] for i in selection[split]} for split in ('train', 'validation', 'test')]
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError('选模协议存在完整输入重叠')
    stats = np.load(openface / 'stats196.npy', allow_pickle=False)
    for split, indices in selection.items():
        if not len(indices) or not np.isfinite(stats[indices]).all():
            raise ValueError('MLP相同样本协议包含无效行')
    mask = arrays['chunk_valid_counts'] > 0
    train = selection['train']
    visual_scaler = fit_normalization(arrays['chunks'][train], mask[train], arrays['i3d'][train])
    mlp_scaler = baseline.fit_train_scaler(stats[train])
    preprocessing = {'fit_scope': 'joint_training_only', 'fit_count': len(train), 'train_indices_sha256': hashlib.sha256(train.tobytes()).hexdigest(), 'visual': visual_scaler, 'mlp': {'mean': mlp_scaler.mean_.tolist(), 'scale': mlp_scaler.scale_.tolist()}}
    def partition(indices):
        x, low = normalize_inputs(arrays['chunks'][indices], mask[indices], arrays['i3d'][indices], visual_scaler)
        return {'visual': (torch.from_numpy(x), torch.from_numpy(low), torch.from_numpy(mask[indices])), 'mlp': (torch.from_numpy(baseline.transform_features(mlp_scaler, stats[indices])),), 'labels': torch.from_numpy(labels[indices].copy()), 'ids': torch.from_numpy(indices.copy())}
    train_data, val_data = partition(train), partition(selection['validation'])
    # 测试变换延迟到全部训练结束；训练器不接收下面的闭包。
    official_test = protocols['official_available_joint_visual']['test']
    if any(not np.isin(value['test'], official_test).all() for value in protocols.values()):
        raise ValueError('报告测试集不是官方联合超集的子集')
    fingerprints = {'visual_metadata': io.sha256_file(cache / 'metadata.json'), 'openface_metadata': io.sha256_file(old_meta_path), 'stats196': io.sha256_file(openface / 'stats196.npy')}
    return {'train': train_data, 'validation': val_data, 'test_factory': lambda: partition(official_test), 'test_indices': official_test, 'protocols': protocols, 'manifest': rows, 'preprocessing': preprocessing, 'fingerprints': fingerprints}


def make_online(method, config):
    if method == 'mlp':
        return baseline.MLP(config['mlp']['input_dim'], config['mlp']['hidden_dim'], 4, config['mlp']['dropout'])
    return VisualModel(config['model'], 'score' if method == 'mocorank' else 'ce')


def predict(model, method, inputs, batch_size):
    model.eval()
    predictions, outputs = [], []
    with torch.inference_mode():
        for start in range(0, len(inputs[0]), batch_size):
            values = tuple(value[start:start + batch_size] for value in inputs)
            output = model(*values) if method == 'mlp' else model(*values)[0]
            if not torch.isfinite(output).all():
                raise ValueError('推理输出非有限')
            outputs.append(output.clone())
            predictions.append(scores_to_labels(output) if method == 'mocorank' else output.argmax(1))
    return torch.cat(predictions).numpy(), torch.cat(outputs).numpy()


@torch.no_grad()
def initialize_pool(ranker, train, config, seed):
    selected = balanced_initial_indices(train['labels'], config['mocorank']['pool_size'], torch.Generator().manual_seed(seed + 7919))
    for start in range(0, len(selected), config['batch_size']):
        local = selected[start:start + config['batch_size']]
        scores, embedding, _ = ranker.key(*(value[local] for value in train['visual']))
        ranker.pool.enqueue(scores, train['labels'][local], embedding, train['ids'][local])
    return {'size': int(ranker.pool.count), 'class_counts': torch.bincount(ranker.pool.labels, minlength=4).tolist(), 'source': 'training_only', 'sample_ids': ranker.pool.snapshot()[3].tolist()}


def _resume(directory, fingerprints):
    pointer = directory / 'resume.json'
    if not pointer.exists():
        return None
    record = json.loads(pointer.read_text(encoding='utf-8'))
    check_artifacts(directory, {record['file']: record['record']})
    state = torch.load(directory / record['file'], map_location='cpu', weights_only=False)
    if state['fingerprints'] != fingerprints:
        raise ValueError('恢复点与本次输入/配置/代码不同')
    return state


def train_one(method, seed, train, validation, config, directory, fingerprints, stop_after_epoch=None):
    """不接收测试输入；每epoch保存模型/池/优化器/调度器/RNG以便断点续跑。"""
    directory = Path(directory)
    result_path = directory / 'training.json'
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result['status'] != 'training_complete' or result['fingerprints'] != fingerprints:
            raise ValueError('已完成训练与本次来源不一致')
        check_artifacts(directory, result['artifacts'])
        print(f'{method}/seed{seed}: 已校验并复用完整训练。', flush=True)
        return result
    if directory.exists() and any(directory.iterdir()) and not (directory / 'resume.json').exists():
        raise ValueError('训练目录有未完成内容且无恢复指针，请另设输出目录')
    directory.mkdir(parents=True, exist_ok=True)
    seed_all(seed, config['num_threads'])
    online = make_online(method, config)
    ranker = MomentumRanker(online, config['mocorank']['pool_size'], config['mocorank']['momentum'], config['mocorank']['reduction'], config['mocorank']['detach_margin']) if method == 'mocorank' else None
    stateful = ranker if ranker is not None else online
    optimizer = torch.optim.AdamW(online.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config['max_epochs'], eta_min=config['min_learning_rate'])
    kind = 'mlp' if method == 'mlp' else 'visual'
    inputs = train[kind]
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*inputs, train['labels'], train['ids']), batch_size=config['batch_size'], shuffle=True, generator=generator, num_workers=0, drop_last=False)
    history, best_score, best_epoch, best_state, best_validation, stale, start_epoch = [], -1., 0, None, None, 0, 1
    initialization, elapsed_before = None, 0.
    state = _resume(directory, fingerprints)
    if state is not None:
        stateful.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        history, best_score, best_epoch, best_state, best_validation, stale = (state[k] for k in ('history', 'best_score', 'best_epoch', 'best_state', 'best_validation', 'stale'))
        start_epoch = state['epoch'] + 1
        initialization, elapsed_before = state['initialization'], state['elapsed_seconds']
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng']); generator.set_state(state['loader_rng'])
        print(f'{method}/seed{seed}: 从epoch{start_epoch}恢复。', flush=True)
    elif ranker is not None:
        initialization = initialize_pool(ranker, train, config, seed)
    started = time.monotonic()
    for epoch in range(start_epoch, config['max_epochs'] + 1):
        if stale >= config['early_stopping_patience']:
            break
        stateful.train()
        loss_total, sample_count = 0., 0
        lr = optimizer.param_groups[0]['lr']
        for batch in loader:
            batch_inputs, labels, ids = tuple(batch[:-2]), batch[-2], batch[-1]
            optimizer.zero_grad(set_to_none=True)
            if ranker is not None:
                loss, pending = ranker.loss_and_pending(batch_inputs, labels, ids)
            else:
                logits = online(*batch_inputs) if method == 'mlp' else online(*batch_inputs)[0]
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('训练损失非有限')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in online.parameters()):
                raise ValueError('训练梯度非有限')
            optimizer.step()
            if ranker is not None:
                ranker.pool.enqueue(*pending)
            loss_total += float(loss.detach()) * len(labels); sample_count += len(labels)
        if ranker is not None and not torch.isin(ranker.pool.sample_ids, train['ids']).all():
            raise ValueError('ScorePool混入非训练样本')
        prediction, _ = predict(online, method, validation[kind], config['batch_size'])
        metrics = baseline.compute_metrics(validation['labels'].numpy(), prediction)
        score = metrics['macro_f1']
        if score > best_score:
            best_score, best_epoch, best_validation, stale = score, epoch, metrics, 0
            best_state = {k: v.detach().clone() for k, v in online.state_dict().items()}
        else:
            stale += 1
        history.append({'epoch': epoch, 'learning_rate': lr, 'train_loss': loss_total / sample_count, 'validation_macro_f1': score, 'validation_accuracy': metrics['accuracy'], 'validation_avgacc': metrics['balanced_accuracy'], 'best_epoch': best_epoch, 'stale_epochs': stale})
        scheduler.step()
        checkpoint = {'fingerprints': fingerprints, 'epoch': epoch, 'model': stateful.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'history': history, 'best_score': best_score, 'best_epoch': best_epoch, 'best_state': best_state, 'best_validation': best_validation, 'stale': stale, 'initialization': initialization, 'elapsed_seconds': elapsed_before + time.monotonic() - started, 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(), 'loader_rng': generator.get_state()}
        # 交替写两个槽，再原子更新指针；中断时旧槽仍完整。
        checkpoint_name = f'last_{epoch % 2}.pt'
        atomic_torch_save(directory / checkpoint_name, checkpoint)
        io.save_json_atomic(directory / 'resume.json', {'file': checkpoint_name, 'record': file_record(directory / checkpoint_name)})
        io.write_csv(directory / 'training_history.csv', history, list(history[0]))
        print(f'{method}/seed{seed} epoch{epoch:04d}: loss={loss_total/sample_count:.4f}; valF1={score:.4f}; best={best_epoch}; stale={stale}; elapsed={checkpoint["elapsed_seconds"]:.1f}s', flush=True)
        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            return {'status': 'interrupted_for_test', 'epoch': epoch}
    if best_state is None:
        raise ValueError('训练未得到最佳权重')
    online.load_state_dict(best_state)
    atomic_torch_save(directory / 'best_model.pt', best_state)
    result = {'status': 'training_complete', 'method': method, 'seed': seed, 'fingerprints': fingerprints, 'best_epoch': best_epoch, 'epochs_run': len(history), 'selected_validation': best_validation, 'initial_pool': initialization, 'elapsed_seconds': elapsed_before + time.monotonic() - started, 'training_sample_count': len(train['ids']), 'validation_sample_count': len(validation['ids']), 'training_class_counts': torch.bincount(train['labels'], minlength=4).tolist(), 'test_used_for_selection': False, 'artifacts': {name: file_record(directory / name) for name in ('best_model.pt', 'training_history.csv', 'resume.json')}}
    io.save_json_atomic(result_path, result)
    return result
