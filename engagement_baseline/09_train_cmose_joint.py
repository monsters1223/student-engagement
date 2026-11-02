"""相同联合可用协议上的MLP/CE/MoCoRank三种子实验；全部选模后统一测试。"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from cmose_joint_training import (ROOT, baseline, check_artifacts, file_record, io,
                                  load_joint_data, make_online, predict, train_one)


def validate_config(config):
    if config['methods'] != ['mlp', 'ce', 'mocorank'] or len(config['seeds']) < 3 or len(set(config['seeds'])) != len(config['seeds']):
        raise ValueError('正式配置需包含MLP/CE/MoCoRank和至少3个不重复种子')
    if any(type(seed) is not int or not 0 <= seed < 2**32 - 7919 for seed in config['seeds']):
        raise ValueError('随机种子非法')
    if config['selection_protocol'] != 'full_csv_overlap_filtered_joint_visual' or config['report_protocols'] != ['official_available_joint_visual', 'full_csv_overlap_filtered_joint_visual']:
        raise ValueError('当前脚本仅支持已固定的两套联合协议')
    if config['device'] != 'cpu' or config['optimizer'] != 'AdamW' or config['sampling'] != 'shuffle_without_class_sampler' or config['selection_metric'] != 'macro_f1':
        raise ValueError('当前实现仅支持CPU/AdamW/打乱采样/验证MacroF1选模')
    for name in ('max_epochs', 'early_stopping_patience', 'batch_size', 'num_threads'):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError('非法训练配置：' + name)
    if not 0 < config['min_learning_rate'] <= config['learning_rate'] or config['weight_decay'] < 0:
        raise ValueError('非法优化器配置')
    settings = config['mocorank']
    if settings['initialization'] != 'balanced_training_samples_with_replacement' or settings['update_order'] != 'ema_forward_old_pool_loss_backward_step_enqueue_pre_step_keys':
        raise ValueError('未实现的池初始化或更新策略')
    if settings['reduction'] not in ('pair_mean', 'gap_mean_sum') or type(settings['detach_margin']) is not bool:
        raise ValueError('非法损失策略')
    if settings['pool_size'] < 4 or settings['pool_size'] % 4 or not 0 <= settings['momentum'] < 1:
        raise ValueError('非法池容量或动量')


def evaluate_one(method, seed, directory, training, test, data, config, fingerprints):
    directory = Path(directory)
    path = directory / 'evaluation.json'
    expected = {**fingerprints, 'selected_checkpoint': io.sha256_file(directory / 'best_model.pt')}
    if path.exists():
        result = json.loads(path.read_text(encoding='utf-8'))
        if result['fingerprints'] != expected or result['status'] != 'complete':
            raise ValueError('已有测试结果与选定模型不一致')
        check_artifacts(directory, result['artifacts'])
        return result
    model = make_online(method, config)
    model.load_state_dict(torch.load(directory / 'best_model.pt', map_location='cpu', weights_only=True))
    predictions, values = predict(model, method, test['mlp' if method == 'mlp' else 'visual'], config['batch_size'])
    truth, ids = test['labels'].numpy(), test['ids'].numpy()
    metrics, per_class, rows = {}, [], []
    majority = baseline.majority_class(data['train']['labels'].numpy())
    for name, splits in data['protocols'].items():
        mask = np.isin(ids, splits['test'])
        metrics[name] = baseline.compute_metrics(truth[mask], predictions[mask])
        per_class.extend({'protocol': name, **row} for row in metrics[name]['per_class'])
    for i, global_id in enumerate(ids):
        row = {'cache_index': int(global_id), 'sample_id': data['manifest'][int(global_id)]['sample_id'], 'true_label': int(truth[i]), 'prediction': int(predictions[i]), 'majority_prediction': majority, 'score': float(values[i]) if method == 'mocorank' else '', **{name: int(global_id in set(splits['test'].tolist())) for name, splits in data['protocols'].items()}}
        if method != 'mocorank':
            row.update({f'logit_{label}': float(values[i, label]) for label in range(4)})
        rows.append(row)
    io.write_csv(directory / 'predictions_test.csv', rows, list(rows[0]))
    io.write_csv(directory / 'per_class_test.csv', per_class, list(per_class[0]))
    result = {'status': 'complete', 'method': method, 'seed': seed, 'fingerprints': expected, 'best_epoch': training['best_epoch'], 'epochs_run': training['epochs_run'], 'metrics': metrics, 'test_model_inference_pass_count': 1, 'test_used_for_selection': False, 'artifacts': {name: file_record(directory / name) for name in ('predictions_test.csv', 'per_class_test.csv')}}
    io.save_json_atomic(path, result)
    return result


def aggregate(evaluations, data, config, output, fingerprints):
    rows = []
    for protocol in config['report_protocols']:
        for method in config['methods']:
            selected = [r for r in evaluations if r['method'] == method]
            if sorted(r['seed'] for r in selected) != sorted(config['seeds']):
                raise ValueError('汇总缺少预声明种子，不得选择最好种子')
            row = {'protocol': protocol, 'method': method, 'seed_count': len(selected), 'test_sample_count': selected[0]['metrics'][protocol]['sample_count']}
            for metric in ('accuracy', 'balanced_accuracy', 'macro_f1'):
                values = [r['metrics'][protocol][metric] for r in selected]
                row[metric + '_mean'], row[metric + '_std'] = float(np.mean(values)), float(np.std(values, ddof=1))
            rows.append(row)
    io.write_csv(output / 'comparison.csv', rows, list(rows[0]))
    train_counts = torch.bincount(data['train']['labels'], minlength=4).tolist()
    lines = ['# 相同联合可用样本上的三种子比较', '', f"预声明种子：{config['seeds']}。表中为均值±样本标准差（ddof=1），单位%。", '全部模型均先在filtered验证集选定；随后各自只对官方联合测试超集推理一次，filtered结果由同一预测切片。', '', '| 协议 | 方法 | N | Accuracy | AvgAcc | Macro-F1 |', '|---|---|---:|---:|---:|---:|']
    for row in rows:
        parts = [f"{row[m + '_mean']*100:.2f}±{row[m + '_std']*100:.2f}" for m in ('accuracy', 'balanced_accuracy', 'macro_f1')]
        lines.append(f"| {row['protocol']} | {row['method']} | {row['test_sample_count']} | " + ' | '.join(parts) + ' |')
    lines += ['', f'共同训练集类别数HD/DE/EG/HE：{train_counts}。', 'MLP仅使用196维OpenFace统计；CE和MoCoRank共享重建的OpenFace/I3D主干，因此只有CE/MoCoRank更接近训练机制消融。', '主实验采用论文全配对均值、代码式detach margin和EMA时点、真实训练样本初始化。与公开代码逐距离求均值之和等差异见操作说明。', '使用验证Macro-F1每轮选模及patience30早停；不等同于论文固定1200轮全部设置的精确复现。', '这三组种子是初步稳定性检查，不构成显著性或创新结论；第二数据集、跨学生评估、BERT/声学尚未完成。', '']
    (output / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    result = {'status': 'complete', 'fingerprints': fingerprints, 'config': config, 'protocol_counts': {name: {split: len(ids) for split, ids in splits.items()} for name, splits in data['protocols'].items()}, 'rows': rows, 'runs': [{'method': r['method'], 'seed': r['seed'], 'best_epoch': r['best_epoch'], 'epochs_run': r['epochs_run']} for r in evaluations], 'all_models_selected_before_testing': True, 'test_used_for_selection': False, 'artifacts': {name: file_record(output / name) for name in ('comparison.csv', 'summary.md', 'plan.json', 'preprocessing.json')}}
    io.save_json_atomic(output / 'results.json', result)
    return result


def run(cache, openface, config_path, output, phase='all'):
    cache, openface, config_path, output = [Path(p).resolve() for p in (cache, openface, config_path, output)]
    if output == ROOT / 'data' or ROOT / 'data' in output.parents:
        raise ValueError('正式结果不能写入数据目录')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    validate_config(config)
    print('[1/5] 校验共同协议、缓存和代码；只用训练集拟合标准化。', flush=True)
    data = load_joint_data(cache, openface, config)
    fingerprints = {**data['fingerprints'], 'config': io.sha256_file(config_path), **{name: io.sha256_file(ROOT / name) for name in ('cmose_visual.py', 'cmose_mocorank.py', 'cmose_joint_training.py', 'cmose_training_io.py', '05_train_cmose_mlp.py', '06_prepare_cmose_visual.py', '09_train_cmose_joint.py')}, 'runtime': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__}}
    plan_path = output / 'plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        if plan['fingerprints'] != fingerprints or plan['config'] != config:
            raise ValueError('已有实验计划的输入/配置/代码不同，请指定新输出目录')
        check_artifacts(output, {'preprocessing.json': plan['preprocessing_record']})
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError('输出非空且没有完整实验计划')
        output.mkdir(parents=True, exist_ok=True)
        io.save_json_atomic(output / 'preprocessing.json', data['preprocessing'])
        plan = {'config': config, 'fingerprints': fingerprints, 'git_at_start': baseline.git_snapshot(ROOT), 'preprocessing_record': file_record(output / 'preprocessing.json'), 'jobs': [{'method': method, 'seed': seed} for method in config['methods'] for seed in config['seeds']], 'test_policy': 'freeze_all_nine_models_before_any_test_inference'}
        io.save_json_atomic(plan_path, plan)
    print('[2/5] 正式训练或恢复：MLP/CE/MoCoRank × 3 seeds。', flush=True)
    trainings = []
    for method in config['methods']:
        for seed in config['seeds']:
            directory = output / method / f'seed_{seed}'
            run_fingerprints = {**fingerprints, 'method': method, 'seed': seed}
            if phase == 'evaluate' and not (directory / 'training.json').exists():
                raise ValueError('9个模型尚未全部选定，禁止开始测试')
            training = train_one(method, seed, data['train'], data['validation'], config, directory, run_fingerprints)
            trainings.append((method, seed, directory, training, run_fingerprints))
    if phase == 'train':
        print('9组训练与验证选模完成；尚未测试。', flush=True)
        return None
    print('[3/5] 全部模型已固定；现在才创建测试输入。', flush=True)
    test = data['test_factory']()
    evaluations = []
    print('[4/5] 各最佳模型只推理一次官方联合测试超集。', flush=True)
    for method, seed, directory, training, run_fingerprints in trainings:
        evaluation = evaluate_one(method, seed, directory, training, test, data, config, run_fingerprints)
        evaluations.append(evaluation)
    print('[5/5] 汇总预声明全部种子，均值±样本标准差。', flush=True)
    result_path = output / 'results.json'
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result['fingerprints'] != fingerprints:
            raise ValueError('汇总来源不同')
        check_artifacts(output, result['artifacts'])
    else:
        result = aggregate(evaluations, data, config, output, fingerprints)
    for row in result['rows']:
        print(f"{row['protocol']} / {row['method']}: Acc={row['accuracy_mean']*100:.2f}±{row['accuracy_std']*100:.2f}; AvgAcc={row['balanced_accuracy_mean']*100:.2f}±{row['balanced_accuracy_std']*100:.2f}; F1={row['macro_f1_mean']*100:.2f}±{row['macro_f1_std']*100:.2f}", flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data/cmose_cache/visual_v1')
    parser.add_argument('--openface-cache', type=Path, default=ROOT / 'data/cmose_cache/openface_v1')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cmose_joint_training_v2.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/cmose_joint_training_v2')
    parser.add_argument('--phase', choices=['all', 'train', 'evaluate'], default='all')
    args = parser.parse_args()
    run(args.cache_dir, args.openface_cache, args.config, args.output_dir, args.phase)
