"""只用真实训练数据核验MoCoRank损失、动量网络和FIFO，先于正式训练运行。"""
import argparse
import json
from pathlib import Path

import torch

from cmose_joint_training import (ROOT, check_artifacts, file_record, initialize_pool,
                                  io, load_joint_data, make_online, seed_all)
from cmose_mocorank import MomentumRanker


def run(cache, openface, config_path, output):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    if output == ROOT / 'data' or (ROOT / 'data') in output.parents:
        raise ValueError('检查结果不能写入数据目录')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    data = load_joint_data(cache, openface, config)
    fingerprints = {**data['fingerprints'], **{name: io.sha256_file(ROOT / name) for name in ('cmose_mocorank.py', 'cmose_joint_training.py', 'cmose_training_io.py', 'cmose_visual.py', '08_check_cmose_mocorank.py')}, 'config': io.sha256_file(config_path)}
    result_path = output / 'report.json'
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result['fingerprints'] != fingerprints or result['status'] != 'complete':
            raise ValueError('已有检查报告来源不同，请指定新输出目录')
        check_artifacts(output, result['artifacts'])
        print('MoCoRank真实训练批次检查报告校验复用。', flush=True)
        return result
    if output.exists() and any(output.iterdir()):
        raise ValueError('输出非空且未完成')
    train = data['train']
    seed_all(config['seeds'][0], config['num_threads'])
    online = make_online('mocorank', config)
    settings = config['mocorank']
    ranker = MomentumRanker(online, settings['pool_size'], settings['momentum'], settings['reduction'], settings['detach_margin'])
    initialization = initialize_pool(ranker, train, config, config['seeds'][0])
    selected = torch.cat([torch.nonzero(train['labels'] == label).flatten()[:8] for label in range(4)])
    inputs = tuple(value[selected] for value in train['visual'])
    labels, ids = train['labels'][selected], train['ids'][selected]
    optimizer = torch.optim.AdamW(online.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    before = {name: value.detach().clone() for name, value in online.named_parameters()}
    losses = []
    for step in range(3):
        ranker.train()
        optimizer.zero_grad(set_to_none=True)
        pointer = int(ranker.pool.pointer)
        loss, pending = ranker.loss_and_pending(inputs, labels, ids)
        loss.backward()
        gradients = [p.grad for p in online.parameters()]
        if any(g is None or not torch.isfinite(g).all() for g in gradients):
            raise ValueError('在线网络梯度缺失或非有限')
        if any(p.grad is not None for p in ranker.key.parameters()) or ranker.key.training:
            raise ValueError('动量网络产生梯度或处于train模式')
        optimizer.step()
        ranker.pool.enqueue(*pending)
        if int(ranker.pool.pointer) != (pointer + len(ids)) % settings['pool_size']:
            raise ValueError('FIFO指针未正确移动')
        if not torch.isin(ranker.pool.sample_ids, train['ids']).all():
            raise ValueError('池中存在非训练ID')
        losses.append(float(loss.detach()))
        print(f'MoCoRank step {step + 1}: loss={losses[-1]:.6f}; pool={int(ranker.pool.count)}; ptr={int(ranker.pool.pointer)}', flush=True)
    updated = sum(not torch.equal(before[name], p) for name, p in online.named_parameters())
    if not updated:
        raise ValueError('在线参数未更新')
    output.mkdir(parents=True, exist_ok=True)
    io.save_json_atomic(output / 'config_snapshot.json', config)
    result = {'status': 'complete', 'fingerprints': fingerprints, 'seed': config['seeds'][0], 'training_ids': ids.tolist(), 'source_split': 'train', 'pool_initialization': initialization, 'losses': losses, 'pool_pointer_after_3_steps': int(ranker.pool.pointer), 'online_updated_parameter_tensors': updated, 'key_requires_grad': False, 'key_training_mode': ranker.key.training, 'validation_inference_count': 0, 'test_inference_count': 0, 'artifacts': {'config_snapshot.json': file_record(output / 'config_snapshot.json')}}
    io.save_json_atomic(result_path, result)
    print('真实MoCoRank检查通过：' + str(result_path), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data/cmose_cache/visual_v1')
    parser.add_argument('--openface-cache', type=Path, default=ROOT / 'data/cmose_cache/openface_v1')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cmose_joint_training_v2.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/cmose_mocorank_check_v3')
    args = parser.parse_args()
    run(args.cache_dir, args.openface_cache, args.config, args.output_dir)
