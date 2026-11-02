"""从保存的逐样本预测独立复算三种子指标，核验选模和训练专属引用池。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cmose_training_io import save_json_atomic

ROOT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def metrics_from_predictions(truth, prediction):
    matrix = np.zeros((4, 4), dtype=np.int64)
    np.add.at(matrix, (truth, prediction), 1)
    tp = matrix.diagonal().astype(float)
    support, predicted = matrix.sum(1), matrix.sum(0)
    recall = np.divide(tp, support, out=np.zeros(4), where=support != 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(4), where=support + predicted != 0)
    return {'accuracy': float(tp.sum() / len(truth)), 'balanced_accuracy': float(recall.mean()), 'macro_f1': float(f1.mean()), 'confusion_matrix': matrix.tolist(), 'sample_count': len(truth)}


def audit(output, cache, report):
    summary = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    if summary['status'] != 'complete':
        raise ValueError('正式实验尚未完成')
    plan = json.loads((output / 'plan.json').read_text(encoding='utf-8'))
    assert summary['fingerprints'] == plan['fingerprints'] and summary['config'] == plan['config']
    config = plan['config']
    labels = np.load(cache / 'labels.npy')
    splits = np.load(cache / 'split_codes.npy')
    official = np.load(cache / 'indices_official_available_joint_visual.npy')
    test_ids = official[splits[official] == 2]
    filtered = np.load(cache / 'indices_full_csv_overlap_filtered_joint_visual.npy')
    training_ids = filtered[splits[filtered] == 0]
    train_validation_ids = filtered[splits[filtered] == 1]
    manifest = read_csv(cache / 'manifest.csv')
    recomputed, runs, train_times, eval_times = {}, [], [], []
    for method in config['methods']:
        for seed in config['seeds']:
            directory = output / method / f'seed_{seed}'
            train_path, eval_path = directory / 'training.json', directory / 'evaluation.json'
            training = json.loads(train_path.read_text(encoding='utf-8'))
            evaluation = json.loads(eval_path.read_text(encoding='utf-8'))
            assert training['fingerprints'] == {**plan['fingerprints'], 'method': method, 'seed': seed}
            for container in (training, evaluation):
                for name, record in container['artifacts'].items():
                    assert Path(name).name == name
                    assert (directory / name).stat().st_size == record['bytes']
                    assert digest(directory / name) == record['sha256']
            assert digest(directory / 'best_model.pt') == evaluation['fingerprints']['selected_checkpoint']
            history = read_csv(directory / 'training_history.csv')
            first_best = max(range(len(history)), key=lambda i: float(history[i]['validation_macro_f1']))
            assert first_best + 1 == training['best_epoch'] == evaluation['best_epoch']
            assert abs(float(history[first_best]['validation_macro_f1']) - training['selected_validation']['macro_f1']) < 1e-12
            assert len(history) == training['epochs_run'] == evaluation['epochs_run']
            assert training['training_sample_count'] == len(training_ids)
            assert training['validation_sample_count'] == len(train_validation_ids)
            assert not evaluation['test_used_for_selection'] and evaluation['test_model_inference_pass_count'] == 1
            rows = read_csv(directory / 'predictions_test.csv')
            ids = np.array([int(row['cache_index']) for row in rows])
            truth = np.array([int(row['true_label']) for row in rows])
            predictions = np.array([int(row['prediction']) for row in rows])
            assert np.array_equal(ids, test_ids) and np.array_equal(truth, labels[ids])
            assert [row['sample_id'] for row in rows] == [manifest[int(i)]['sample_id'] for i in ids]
            if method == 'mocorank':
                score = np.array([float(row['score']) for row in rows])
                assert np.isfinite(score).all() and (np.abs(score) <= 1.000001).all()
                assert np.array_equal(np.searchsorted([-.5, 0, .5], score, side='right'), predictions)
                pointer = json.loads((directory / 'resume.json').read_text(encoding='utf-8'))
                assert digest(directory / pointer['file']) == pointer['record']['sha256']
                state = torch.load(directory / pointer['file'], weights_only=False, map_location='cpu')
                assert torch.isin(state['model']['pool.sample_ids'], torch.from_numpy(training_ids)).all()
                assert int(state['model']['pool.count']) == config['mocorank']['pool_size']
                assert training['initial_pool']['class_counts'] == [config['mocorank']['pool_size'] // 4] * 4
                assert set(training['initial_pool']['sample_ids']).issubset(set(training_ids.tolist()))
            else:
                logits = np.array([[float(row['logit_' + str(i)]) for i in range(4)] for row in rows])
                assert np.isfinite(logits).all() and np.array_equal(logits.argmax(1), predictions)
            for protocol in config['report_protocols']:
                indices = np.load(cache / ('indices_' + protocol + '.npy'))
                expected = indices[splits[indices] == 2]
                mask = np.array([int(row[protocol]) for row in rows], dtype=bool)
                assert np.array_equal(ids[mask], expected)
                calculated = metrics_from_predictions(truth[mask], predictions[mask])
                reported = evaluation['metrics'][protocol]
                for key in ('accuracy', 'balanced_accuracy', 'macro_f1'):
                    assert abs(calculated[key] - reported[key]) < 1e-12
                assert calculated['confusion_matrix'] == reported['confusion_matrix']
                assert calculated['sample_count'] == reported['sample_count']
                recomputed[(method, seed, protocol)] = calculated
            runs.append({'method': method, 'seed': seed, 'best_epoch': training['best_epoch'], 'epochs_run': training['epochs_run'], 'verified': True})
            train_times.append(train_path.stat().st_mtime_ns)
            eval_times.append(eval_path.stat().st_mtime_ns)
    assert max(train_times) <= min(eval_times), '测试文件生成早于全部选模完成'
    assert len(list(output.glob('*/seed_*/training.json'))) == len(runs)
    for row in summary['rows']:
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1'):
            values = [recomputed[(row['method'], seed, row['protocol'])][metric] for seed in config['seeds']]
            assert abs(np.mean(values) - row[metric + '_mean']) < 1e-12
            assert abs(np.std(values, ddof=1) - row[metric + '_std']) < 1e-12
    preprocessing = json.loads((output / 'preprocessing.json').read_text(encoding='utf-8'))
    assert preprocessing['fit_count'] == len(training_ids)
    assert preprocessing['train_indices_sha256'] == hashlib.sha256(training_ids.tobytes()).hexdigest()
    result = {'status': 'passed', 'run_count': len(runs), 'all_prediction_metrics_recomputed': True, 'all_confusion_matrices_recomputed': True, 'all_first_best_epochs_checked': True, 'all_training_completed_before_test_files': True, 'all_mocorank_pool_ids_training_only': True, 'all_predeclared_seeds_included': True, 'standard_deviation_ddof': 1, 'runs': runs, 'results_sha256': digest(output / 'results.json'), 'audit_script_sha256': digest(Path(__file__))}
    report.parent.mkdir(parents=True, exist_ok=True)
    save_json_atomic(report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results/cmose_joint_training_v2')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'data/cmose_cache/visual_v1')
    parser.add_argument('--report', type=Path, default=ROOT / 'data/cmose_audit/mocorank_implementation/results_verification.json')
    args = parser.parse_args()
    audit(args.results_dir, args.cache_dir, args.report)
