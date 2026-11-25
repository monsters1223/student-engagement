"""Aggregate all three seeds without dropping runs or selecting by HD recall."""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cmose_training_io import save_json_atomic
from visual_contrastive import MODES


def aggregate(root,smoke=False):
    cs={s:json.loads((root/str(s)/'comparison.json').read_text(encoding='utf-8')) for s in (42,43,44)}
    for s,c in cs.items():
        if c['seed']!=s or c['smoke'] is not smoke or c['version']!='cmose_visual_contrastive_v1' or set(c['modes'])!=set(MODES):
            raise ValueError('Invalid comparison scope')
    def stats(values):return dict(values=values,mean=statistics.mean(values),sample_sd=statistics.stdev(values))
    summary=dict(seeds=[42,43,44],smoke=smoke,statistics={},paired_deltas={},candidate_evidence={},
                 caveat='Development validation reused; no final test, no statistical significance claim.')
    lines=['# 视觉A/B/C结果分析','', '三种子全部保留，均值±样本SD(ddof=1)。仅开发验证集；无test结果。', '',
           '| 设置 | Macro-F1 | HD Precision | HD Recall | HD F1 | HD平均误报数 |',
           '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        metrics=[c['modes'][mode]['metrics']['overall'] for c in cs.values()]
        result={key:stats([m[key] for m in metrics]) for key in ('macro_f1','balanced_accuracy','accuracy','ordinal_mae')}
        result['per_class']=[{k:stats([m['per_class'][c][k] for m in metrics]) for k in ('precision','recall','f1','support','predicted')} for c in range(4)]
        result['HD_false_positives']=stats([m['per_class'][0]['predicted']-m['confusion_matrix_true_rows'][0][0] for m in metrics])
        costs=[];positive_by_seed=[]
        for seed in cs:
            history=json.loads((root/str(seed)/mode/'history.json').read_text(encoding='utf-8'))
            costs.append(dict(seed=seed,training_seconds=sum(h['seconds'] for h in history),
                              peak_cuda_bytes=max(h['peak_cuda_bytes'] for h in history)))
            counts={str(c):dict(anchors=0,cross_sample_positive_pairs=0,self_only_anchors=0) for c in range(4)}
            for h in history:
                for step in h['steps']:
                    for c,values in step['positive_statistics'].items():
                        for k,v in values.items():counts[c][k]+=v
            positive_by_seed.append(dict(seed=seed,per_class={c:dict(**v,
                mean_cross_sample_positives_per_anchor=v['cross_sample_positive_pairs']/v['anchors'] if v['anchors'] else None,
                self_only_anchor_fraction=v['self_only_anchors']/v['anchors'] if v['anchors'] else None) for c,v in counts.items()}))
        result['costs']=costs;result['positive_accounting']=positive_by_seed
        summary['statistics'][mode]=result
        f=result['macro_f1'];hd=result['per_class'][0]
        lines.append(f"| {mode} | {100*f['mean']:.2f} ± {100*f['sample_sd']:.2f}% | "+
                     ' | '.join(f"{100*hd[k]['mean']:.2f}%" for k in ('precision','recall','f1'))+
                     f" | {result['HD_false_positives']['mean']:.2f} |")
    for new,old in [('aug_ce','ce'),('aug_supcon','aug_ce'),('aug_supcon','ce')]:
        key=new+'_minus_'+old;paired={}
        for s,c in cs.items():
            a=c['modes'][old]['metrics']['overall'];b=c['modes'][new]['metrics']['overall']
            paired[str(s)]=dict(macro_f1=b['macro_f1']-a['macro_f1'],
                per_class_f1=[b['per_class'][i]['f1']-a['per_class'][i]['f1'] for i in range(4)],
                HD_false_positives=(b['per_class'][0]['predicted']-b['confusion_matrix_true_rows'][0][0])-
                                  (a['per_class'][0]['predicted']-a['confusion_matrix_true_rows'][0][0]))
        summary['paired_deltas'][key]=paired
        summary['candidate_evidence'][key]=all(v['macro_f1']>0 for v in paired.values()) and statistics.mean(v['per_class_f1'][0] for v in paired.values())>=0
        lines+=['',f"{key}：三个种子Macro-F1差值（百分点）为 "+', '.join(f"{100*v['macro_f1']:+.2f}" for v in paired.values())+
                f"；满足预声明总体/HD候选条件：{summary['candidate_evidence'][key]}。"]
    lines+=['','| 设置/种子 | best epoch | HD F1 | DE F1 | EG F1 | HE F1 |','|---|---:|---:|---:|---:|---:|']
    for s,c in cs.items():
        for mode in MODES:
            r=c['modes'][mode];d=r['metrics']['overall']
            lines.append(f"| {mode}/{s} | {r['best_epoch']} | "+' | '.join(f"{100*x['f1']:.2f}" for x in d['per_class'])+' |')
    lines+=['','保留全部混淆矩阵、逐类支持数和V/VAT等自然切片于各seed的comparison.json。额外投影计算不属于严格等FLOPs。',
            'summary.json同时报告每种子训练耗时（不含验证、保存和中断未完成轮开销）、峰值显存、逐类跨样本正对均数和仅自身另一视图正对比例。',
            '只改善总体时可作总体基线候选，不能称解决HD；C若超过B但未超过A，不称完整方法优于基线。',
            '本轮结束后不自动追加增强、温度、权重搜索，不自动接上下文。SupCon单配置结果不能否定或证明所有对比学习方案。']
    if smoke:lines.insert(2,'仅smoke流程核验，不是研究成绩。')
    save_json_atomic(root/'summary.json',summary)
    (root/'视觉ABC结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();aggregate(a.root,a.smoke)
