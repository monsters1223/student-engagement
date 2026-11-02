"""第六步：只使用真实训练样本检查视觉主干，不产生验证/测试成绩。"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cmose_visual import VisualModel, fit_normalization, load_numbered, normalize_inputs, scores_to_labels

prepare06 = load_numbered('06_prepare_cmose_visual.py', 'prepare06_smoke')
io = prepare06.cache04
ROOT = Path(__file__).resolve().parent


def gradient_norms(model):
    result = {}
    for name, module in [('tcn', model.backbone.tcn), ('attention_query', model.backbone.attention_query), ('i3d_projection', model.backbone.i3d_projection), ('head', model.head)]:
        parameters = [p for p in module.parameters() if p.requires_grad]
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
            raise ValueError(f'{name}梯度缺失或非有限')
        norm = float(sum(p.grad.square().sum().item() for p in parameters) ** 0.5)
        if norm <= 0:
            raise ValueError(f'{name}梯度全零')
        result[name] = norm
    return result


def run_smoke(cache, config_path, output):
    cache, config_path, output = [Path(path).resolve() for path in (cache, config_path, output)]
    if cache == output or cache in output.parents or output in cache.parents:
        raise ValueError('结果目录不能覆盖缓存')
    meta_path = cache / 'metadata.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if metadata['status'] != 'complete' or metadata['config'] != config:
        raise ValueError('缓存未完成或配置不一致；请先运行06')
    print('[1/4] 验证视觉缓存及代码来源。', flush=True)
    prepare06.validate_cache(cache, metadata)
    fingerprints = {p.name: io.sha256_file(p) for p in (meta_path, config_path, Path(__file__), ROOT / 'cmose_visual.py', ROOT / '06_prepare_cmose_visual.py', ROOT / '04_prepare_cmose_openface.py')}
    for path in (ROOT / 'cmose_visual.py', ROOT / '06_prepare_cmose_visual.py', config_path):
        if fingerprints[path.name] != metadata['fingerprints'][path.name]:
            raise ValueError('缓存构建代码/配置已变动，请使用匹配版本或新建缓存')
    result_path = output / 'smoke_report.json'
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result['status'] != 'complete' or result['fingerprints'] != fingerprints:
            raise ValueError('已有结果来源不同，请另设--output-dir')
        for name, info in result['artifacts'].items():
            path = output / name
            if Path(name).name != name or path.stat().st_size != info['bytes'] or io.sha256_file(path) != info['sha256']:
                raise ValueError(f'检查结果文件缺失或损坏：{name}')
        print('检查报告与权重完整，已复用；未重新训练。', flush=True)
        return result
    if output.exists() and any(output.iterdir()):
        raise ValueError('结果目录非空且未完成，请另设输出目录')
    settings = config['smoke']
    random.seed(settings['seed'])
    np.random.seed(settings['seed'])
    torch.manual_seed(settings['seed'])
    torch.set_num_threads(settings['num_threads'])
    torch.use_deterministic_algorithms(True)
    arrays = {name: np.load(cache / (name + '.npy'), allow_pickle=False) for name in ('chunks', 'chunk_valid_counts', 'i3d', 'labels', 'split_codes', 'indices_full_csv_overlap_filtered_joint_visual')}
    indices = arrays['indices_full_csv_overlap_filtered_joint_visual']
    if len(np.unique(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= len(arrays['labels'])):
        raise ValueError('协议索引非法')
    train = indices[arrays['split_codes'][indices] == 0]
    chosen = []
    for label in range(4):
        candidates = train[arrays['labels'][train] == label]
        if len(candidates) < settings['samples_per_class']:
            raise ValueError('训练集中某类别不足冒烟检查需要的样本')
        chosen.extend(candidates[:settings['samples_per_class']].tolist())
    chosen = np.asarray(chosen, dtype=np.int64)
    if not np.isin(chosen, train).all() or not np.all(arrays['split_codes'][chosen] == 0):
        raise ValueError('冒烟批次混入非训练数据')
    print('[2/4] 仅训练集拟合标准化；选32条训练样本（每类8条）。', flush=True)
    mask = arrays['chunk_valid_counts'] > 0
    scaler = fit_normalization(arrays['chunks'][train], mask[train], arrays['i3d'][train])
    scaler['fit_scope'] = 'full_csv_overlap_filtered_joint_visual_training_only'
    scaler['train_indices_sha256'] = hashlib.sha256(train.tobytes()).hexdigest()
    x, low = normalize_inputs(arrays['chunks'][chosen], mask[chosen], arrays['i3d'][chosen], scaler)
    tensors = (torch.from_numpy(x), torch.from_numpy(low), torch.from_numpy(mask[chosen]))
    labels = torch.from_numpy(arrays['labels'][chosen])
    model = VisualModel(config['model'], head='ce')
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    losses, ce_gradients = [], None
    print('[3/4] CE头：真实训练批次前向、反向、3次参数更新。', flush=True)
    for step in range(settings['steps']):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, embedding, attention = model(*tensors)
        loss = nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise ValueError('非有限训练损失')
        loss.backward()
        ce_gradients = gradient_norms(model)
        optimizer.step()
        losses.append(float(loss.item()))
        print(f'  step {step + 1}: loss={losses[-1]:.6f}', flush=True)
    updated = [name for name, p in model.named_parameters() if not torch.equal(before[name], p)]
    if not updated:
        raise ValueError('参数没有更新')
    # 评分头独立建模，只验证梯度通路。这个人工目标不是MoCoRank训练。
    print('[4/4] 归一化评分头：范围、阈值及独立梯度检查。', flush=True)
    score_model = VisualModel(config['model'], head='score')
    score_model.eval()
    scores, score_embedding, score_attention = score_model(*tensors)
    (scores - 0.123).square().mean().backward()
    score_gradients = gradient_norms(score_model)
    if not ((scores >= -1.000001) & (scores <= 1.000001)).all():
        raise ValueError('评分超出[-1,1]')
    for weights in (attention, score_attention):
        if not torch.allclose(weights.sum(1), torch.ones(len(chosen)), atol=1e-6) or torch.count_nonzero(weights[~tensors[2]]):
            raise ValueError('注意力未正确屏蔽空块')
    manifest = io.read_csv(cache / 'manifest.csv')
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    output.mkdir(parents=True, exist_ok=True)
    io.save_json_atomic(output / 'config_snapshot.json', config)
    io.save_json_atomic(output / 'scaler.json', scaler)
    torch.save(model.state_dict(), output / 'smoke_ce_model.pt')
    summary = '# 视觉主干真实训练批次检查\n\n状态：通过。使用训练集每类8条、共32条；未对验证/测试样本推理。\n\n已检查TCN、I3D引导注意力、I3D拼接、CE头与归一化标量头的梯度。\n\nCE头仅更新3步，权重仅供排错；标量头的人工梯度目标不是MoCoRank。没有新的模型测试准确率。\n'
    (output / 'summary.md').write_text(summary, encoding='utf-8')
    artifact_names = ['config_snapshot.json', 'scaler.json', 'smoke_ce_model.pt', 'summary.md']
    result = {'status': 'complete', 'stage': 'training_only_backbone_smoke', 'fingerprints': fingerprints, 'git_head_before_new_stage_commit': head, 'seed': settings['seed'], 'train_normalization_count': len(train), 'sample_ids': [manifest[int(i)]['sample_id'] for i in chosen], 'source_splits': ['train'], 'steps': len(losses), 'ce_losses': losses, 'ce_gradient_norms': ce_gradients, 'score_gradient_norms': score_gradients, 'updated_parameter_tensors': len(updated), 'shapes': {'chunks': list(x.shape), 'i3d': list(low.shape), 'ce_logits': list(logits.shape), 'embedding': list(embedding.shape), 'attention': list(attention.shape), 'score': list(scores.shape)}, 'score_min': float(scores.detach().min()), 'score_max': float(scores.detach().max()), 'score_predicted_label_ids_for_shape_check_only': scores_to_labels(scores.detach()).tolist(), 'validation_inference_count': 0, 'test_inference_count': 0, 'mocorank_implemented': False, 'artifacts': {name: {'sha256': io.sha256_file(output / name), 'bytes': (output / name).stat().st_size} for name in artifact_names}}
    io.save_json_atomic(result_path, result)
    print('检查通过，报告：' + str(result_path), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data/cmose_cache/visual_v1')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cmose_visual_v1.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/cmose_visual_v1/smoke_seed_42')
    args = parser.parse_args()
    run_smoke(args.cache_dir, args.config, args.output_dir)


if __name__ == '__main__':
    main()
