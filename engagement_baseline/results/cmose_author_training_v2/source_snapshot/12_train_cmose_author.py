"""单种子训练准备：默认仅一轮pilot；--phase train才继续1200轮。"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from cmose_author_compat import PIN, verify_reference
from cmose_author_training import train_one, validate_config
from cmose_joint_training import check_artifacts, file_record
from cmose_training_io import save_json_atomic
from cmose_visual import fit_normalization, load_numbered, normalize_inputs

ROOT = Path(__file__).resolve().parent


def load_data(cache, config):
    cache = Path(cache)
    meta_path = cache/'metadata.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if meta['status'] != 'complete' or meta['config']['model'] != config['model']:
        raise ValueError('Cache and reconstruction model differ')
    prepare = load_numbered('06_prepare_cmose_visual.py', 'prepare06_author_training')
    prepare.validate_cache(cache, meta)
    for name in ('cmose_visual.py', '06_prepare_cmose_visual.py'):
        if file_record(ROOT/name)['sha256'] != meta['fingerprints'][name]:
            raise ValueError('Frozen cache source changed: '+name)
    if config['protocol'] != 'official_available_joint_visual':
        raise ValueError('This experiment fixes the official available visual protocol')
    arrays = {name: np.load(cache/(name+'.npy'), mmap_mode='r', allow_pickle=False)
              for name in ('chunks', 'chunk_valid_counts', 'i3d', 'labels', 'split_codes', 'joint_available')}
    indices = np.load(cache/('indices_'+config['protocol']+'.npy'), allow_pickle=False)
    if indices.dtype != np.int64 or indices.ndim != 1 or len(np.unique(indices)) != len(indices):
        raise ValueError('Invalid protocol indices')
    if np.any(indices < 0) or np.any(indices >= len(arrays['labels'])) or not arrays['joint_available'][indices].all():
        raise ValueError('Protocol includes unavailable visual input')
    partitions = {name: indices[arrays['split_codes'][indices] == code]
                  for name, code in (('train', 0), ('validation', 1), ('test', 2))}
    if {name: len(ids) for name, ids in partitions.items()} != meta['protocol_counts'][config['protocol']]:
        raise ValueError('Protocol counts differ from audited metadata')
    train_indices = partitions['train']
    masks = arrays['chunk_valid_counts'] > 0
    scaler = fit_normalization(arrays['chunks'][train_indices], masks[train_indices], arrays['i3d'][train_indices])
    preprocessing = {'fit_scope': 'official_available_joint_visual_training_only',
                     'fit_count': len(train_indices),
                     'train_indices_sha256': hashlib.sha256(train_indices.tobytes()).hexdigest(),
                     'visual': scaler}
    def partition(ids):
        x, low = normalize_inputs(arrays['chunks'][ids], masks[ids], arrays['i3d'][ids], scaler)
        labels = np.array(arrays['labels'][ids])
        if not np.isin(labels, np.arange(4)).all() or (np.bincount(labels, minlength=4) == 0).any():
            raise ValueError('Training and validation require all four valid labels')
        return {'visual': (torch.from_numpy(x), torch.from_numpy(low), torch.from_numpy(np.array(masks[ids]))),
                'labels': torch.from_numpy(labels), 'ids': torch.from_numpy(ids.copy())}
    # Only train and validation are materialized; there is no test factory.
    return partition(train_indices), partition(partitions['validation']), preprocessing, {
        'visual_metadata_sha256': file_record(meta_path)['sha256'],
        'protocol_counts': {name: len(ids) for name, ids in partitions.items()},
        'train_indices_sha256': preprocessing['train_indices_sha256'],
        'validation_indices_sha256': hashlib.sha256(partitions['validation'].tobytes()).hexdigest()}


def run(config_path, cache, output, phase='pilot'):
    config_path, cache, output = [Path(p).resolve() for p in (config_path, cache, output)]
    if output == ROOT/'data' or ROOT/'data' in output.parents:
        raise ValueError('Output cannot be inside the data directory')
    if phase not in ('pilot', 'train'):
        raise ValueError('Unsupported phase')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    validate_config(config)
    if config['scope'] != 'reconstructed_backbone_paper_optimizer_public_code_mocorank':
        raise ValueError('This run must disclose the reconstructed backbone')
    reference = verify_reference()
    print('[1/3] Verify cache; fit normalization on training only; load no test inputs.', flush=True)
    train, validation, preprocessing, data_info = load_data(cache, config)
    source_names = ('12_train_cmose_author.py', 'cmose_author_training.py', 'cmose_author_compat.py',
                    'cmose_joint_training.py', 'cmose_training_io.py', 'cmose_visual.py', '06_prepare_cmose_visual.py')
    fingerprints = {'config_sha256': file_record(config_path)['sha256'], 'data': data_info,
                    'code': {name: file_record(ROOT/name)['sha256'] for name in source_names},
                    'reference_commit': PIN, 'reference_files': reference,
                    'runtime': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__}}
    plan_path = output/'plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        if plan['fingerprints'] != fingerprints or plan['config'] != config:
            raise ValueError('Run provenance differs; choose a new output directory')
        check_artifacts(output, {'preprocessing.json': plan['preprocessing_record']})
        if json.loads((output/'preprocessing.json').read_text(encoding='utf-8')) != preprocessing:
            raise ValueError('Training normalization changed')
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError('Nonempty output has no experiment plan')
        output.mkdir(parents=True, exist_ok=True)
        save_json_atomic(output/'preprocessing.json', preprocessing)
        save_json_atomic(plan_path, {'config': config, 'fingerprints': fingerprints,
                                    'preprocessing_record': file_record(output/'preprocessing.json'),
                                    'test_policy': 'no_test_loading_or_inference_in_this_entry',
                                    'known_differences': ['local_reconstructed_backbone', 'local_OpenFace_failure_policy',
                                                          'paper_cosine_step_unlike_public_main_no_step',
                                                          'paper_batch_epochs_wd_unlike_public_main_example']})
    print('[2/3] '+('One training epoch pilot; 1200-epoch scheduler retained.' if phase == 'pilot'
                     else 'Continue fixed 1200 epochs; validate each20; no early stopping or test.'), flush=True)
    report = train_one(train, validation, config, output/f'seed_{config["seed"]}', fingerprints,
                       stop_after_epoch=1 if phase == 'pilot' else None)
    print('[3/3] '+report['status']+'; test inference=0', flush=True)
    if phase == 'pilot' and report['status'] == 'pilot_complete':
        elapsed = report['elapsed_seconds']
        summary = ('# CMOSE 单轮训练pilot\n\n'
                   '状态：一轮训练集pilot完成；不等于论文性能复现。\n\n'
                   f'训练{len(train["labels"])}条，验证协议{len(validation["labels"])}条；'
                   f'本轮验证推理{report["validation_inference_count"]}，测试推理0。\n\n'
                   f'单轮耗时{elapsed:.2f}秒；1200轮线性外推约{elapsed*1200/3600:.2f}小时，'
                   '仅供CPU预算，未含后续验证及全部运行波动。\n\n'
                   f'首轮记录：{json.dumps(report["history"][0], ensure_ascii=False)}\n\n'
                   '已保存完整恢复点。当前不继续长训练；用--phase train可从第2轮继续。\n')
        (output/'summary.md').write_text(summary, encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/cmose_author_training_v1.json')
    parser.add_argument('--cache-dir', type=Path, default=ROOT/'data/cmose_cache/visual_v1')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/cmose_author_training_v2')
    parser.add_argument('--phase', choices=('pilot', 'train'), default='pilot')
    args = parser.parse_args()
    run(args.config, args.cache_dir, args.output_dir, args.phase)
