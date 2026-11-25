"""Audit exported DAiSEE artifacts without training or opening test data."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from daisee_visual import sha256, canonical, atomic_json, TemporalHead, seed_all
from cmose_standard_controls import epoch_indices


def main():
    folder=ROOT/'results/colab_daisee_visual_comparison_v1'
    source=Path('D:/downloads/daisee_visual_comparison_v1.zip')
    with ZipFile(source) as z:
        if z.testzip() is not None:raise ValueError('Result ZIP CRC failure')
        colab_verification=json.loads(z.read('verification.json'))
    bundle=json.loads((folder/'bundle_manifest.json').read_text())
    for name,digest in bundle['files'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Bundle file differs '+name)
    if json.loads((folder/'model_config.json').read_text())!=json.loads((ROOT/'configs/daisee_visual_v1.json').read_text()):
        raise ValueError('Exported configuration differs')
    spec=importlib.util.spec_from_file_location('verify_results',ROOT/'tools/verify_daisee_results.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    verified=verifier.verify(folder)
    verifier.close(verified,colab_verification)
    cache=json.loads((folder/'features_identity.json').read_text())
    completed=json.loads((folder/'features_complete.json').read_text())
    if completed['identity']!=cache or completed['total']!=5357+1429:raise ValueError('Extraction completion differs')
    summaries=json.loads((folder/'summary.json').read_text())
    runs=[];perclass=[];checkpoints=[]
    for result in summaries['runs']:
        mode,seed=result['mode'],result['seed'];path=folder/f'{mode}_seed{seed}'
        identity=json.loads((path/'effective_config.json').read_text())
        history=json.loads((path/'history.json').read_text())
        if identity['provenance']['cache_identity']!=cache:raise ValueError('Exported cache identity differs')
        # These are the user's own exported checkpoints, not arbitrary downloaded model code.
        best=torch.load(path/'best.pt',map_location='cpu',weights_only=False)
        last=torch.load(path/'last.pt',map_location='cpu',weights_only=False)
        if canonical(best['identity'])!=canonical(identity) or canonical(last['identity'])!=canonical(identity):
            raise ValueError('Checkpoint identity differs')
        if last['history']!=history or best['best_epoch']!=result['best_epoch'] or last['best_epoch']!=result['best_epoch']:
            raise ValueError('Checkpoint history/selection differs')
        if last['bad']!=history[-1]['bad_epochs']:raise ValueError('Stopping state differs')
        score=history[result['best_epoch']-1]['metrics']
        if tuple(last['best'])!=(score['macro_f1'],score['balanced_accuracy']):raise ValueError('Best score differs')
        model=TemporalHead(identity['config']['dropout']);model.load_state_dict(best['model'],strict=True)
        for key,tensor in best['model'].items():
            if not torch.equal(tensor,last['best_state'][key]) or not tensor.isfinite().all():
                raise ValueError('Best checkpoint tensors differ')
        if not all(t.isfinite().all() for t in last['model'].values()):raise ValueError('Invalid last state')
        steps=sum(h['updates'] for h in history)
        for state in last['optimizer']['state'].values():
            if int(state['step'].item())!=steps:raise ValueError('Optimizer update count differs')
            for key in ['exp_avg','exp_avg_sq']:
                if not state[key].isfinite().all():raise ValueError('Invalid optimizer state')
        if not all(k in last for k in ['rng_cpu','rng_cuda','rng_numpy','rng_python']):raise ValueError('Missing recovery RNG')
        for h in history:
            y=np.array(identity['train_labels']);indices=epoch_indices(y,seed,h['epoch'],mode=='sampler')
            if np.bincount(y[indices],minlength=4).tolist()!=h['sampled_class_counts']:
                raise ValueError('Epoch sampled class counts differ')
            if len(np.unique(indices))!=h['unique_sample_count']:raise ValueError('Sample uniqueness differs')
        seed_all(seed);initial=TemporalHead(identity['config']['dropout'])
        dig=hashlib.sha256()
        for key,value in sorted(initial.state_dict().items()):dig.update(key.encode());dig.update(value.numpy().tobytes())
        initial_matches=dig.hexdigest()==identity['initial_state_sha256']
        checkpoints.append({'mode':mode,'seed':seed,'best_epoch':result['best_epoch'],'stop_epoch':result['epochs'],
                            'optimizer_updates':steps,'checkpoint_best_matches_recovery':True,
                            'epoch_sampling_reconstructed':True,'initial_weights_reconstructed':initial_matches,
                            'local_initial_state_sha256':dig.hexdigest(),
                            'exported_initial_state_sha256':identity['initial_state_sha256'],
                            'completed_epoch_seconds':last.get('completed_epoch_seconds')})
        for r in result['metrics']['per_class']:perclass.append({'mode':mode,'seed':seed,**r})
        runs.append(result)
    aggregate_classes=[]
    for mode in ['ce','weighted','sampler']:
        for label in range(4):
            records=[r for r in perclass if r['mode']==mode and r['label']==label]
            aggregate_classes.append({'mode':mode,'label':label,'support_per_seed':records[0]['support'],
                **{key:{'mean':float(np.mean([r[key] for r in records])),
                        'sample_sd':float(np.std([r[key] for r in records],ddof=1))}
                   for key in ['precision','recall','f1','predicted']}})
    report={'status':'passed','source_zip_sha256':sha256(source),'runs_verified':9,'train_rows':5357,
            'validation_rows':1429,'source_bundle_files_verified':len(bundle['files']),
            'colab_verification_matches_local':True,'checkpoints':checkpoints,'aggregation':summaries['aggregation'],
            'per_class_aggregation':aggregate_classes,'paired_differences':verified['paired_differences'],
            'scope':'Artifact/metric/source/selection/sampling/checkpoint audit. No feature payloads exported; no best-model prediction replay, full decoding, retraining, or final test evaluation.',
            'feature_cost_note':'complete.json reports 6786 reused entries; its invocation time is revalidation time, not original feature-extraction time.'}
    report['initialization_replay']={'local_torch':str(torch.__version__),
        'colab_torch':cache['torch'],'all_match':all(r['initial_weights_reconstructed'] for r in checkpoints),
        'scope':'Paired initial SHA records match within each Colab seed, but local initialization replay can differ across Torch versions; initial tensors were not exported.'}
    report['status']='passed_with_limitations'
    atomic_json(folder/'independent_verification.json',report)
    lines=['# DAiSEE固定视觉特征：三种子验证结果与独立核验','',
           '核验日期：2026-11-18。全部9组通过本地文件来源、逐样本预测指标、选模、抽样及检查点一致性核验。',
           '输入为冻结ImageNet ResNet-18的32×512特征，训练统一Conv1d时序头；该批不是端到端视频微调。',
           '训练5357条，验证1429条，种子42/43/44。以下百分数为均值±样本标准差（ddof=1），均为验证结果。','',
           '| 设置 | Macro-F1(%) | BA(%) | Accuracy(%) | ordinal MAE |','|---|---:|---:|---:|---:|']
    for a in report['aggregation']:
        fields=[f"{100*a[k]['mean']:.2f}±{100*a[k]['sample_sd']:.2f}" for k in ['macro_f1','balanced_accuracy','accuracy']]
        lines.append('| '+a['mode']+' | '+' | '.join(fields)+f" | {a['ordinal_mae']['mean']:.4f}±{a['ordinal_mae']['sample_sd']:.4f} |")
    lines+=['','| 设置 | 类别 | 验证支持数 | Precision均值(%) | Recall均值(%) | F1均值(%) | 预测数均值 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for a in aggregate_classes:
        lines.append(f"| {a['mode']} | {a['label']} | {a['support_per_seed']} | {100*a['precision']['mean']:.2f} | {100*a['recall']['mean']:.2f} | {100*a['f1']['mean']:.2f} | {a['predicted']['mean']:.1f} |")
    lines+=['','平衡采样对CE的Macro-F1配对差：'+ '、'.join(f"seed{r['seed']} {100*r['macro_f1_delta']:+.2f}个百分点" for r in report['paired_differences']['sampler'])+'。',
            '加权CE配对差：'+'、'.join(f"seed{r['seed']} {100*r['macro_f1_delta']:+.2f}个百分点" for r in report['paired_differences']['weighted'])+'。','',
            'CE三个种子的最佳模型均未预测类别0和1。采样使两类开始获得召回，但类别0平均精确率仍低，且总体Accuracy下降、ordinal MAE上升。不能仅按Macro-F1改善推断所有方面都改善。',
            'CMOSE组隔离visual的CE/weighted/sampler Macro-F1为59.65/56.78/58.29%；DAiSEE为28.15/29.91/32.71%。平衡策略相对CE的方向不同，现阶段不支持“逆频率方法在两个数据集均有害”的概括，也尚未验证新机制。',
            '较弱的冻结图像表征/时序头配置可能限制上限，这是待诊断假设。下一步先在Colab检查缓存数值与特征变化、少量真实片段和训练/验证差异，再预声明强表征对照；本轮结果完整保留。','',
            '核验边界：ZIP未包含特征张量，因此本地未用best.pt重放验证预测，也未独立重提全量视觉特征。检查点本身与保存的最佳状态、历史、来源及优化器步数一致。',
            '初始化复算限制：Colab Torch为'+cache['torch']+'，本地为'+str(torch.__version__)+'。同种子三个Colab运行保存的初始权重SHA一致，但本地重新初始化的SHA未全部匹配；未导出初始权重张量，不能称跨环境初始化逐参数复现。该差异需要相同Colab版本才能进一步定位，不改变已保存预测的指标重算结果。',
            '缓存完成记录显示6786条均复用，其171.13秒仅为本次复用检查耗时，不能当作首次特征提取成本。未开展最终测试。',
            '原始ZIP SHA256：'+report['source_zip_sha256']]
    (folder/'结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Artifact audit passed for 9 runs: best/recovery checkpoints, epoch sampling, paired initial records, sources and metrics. Cross-version initialization replay limitation recorded.')


if __name__=='__main__':main()
