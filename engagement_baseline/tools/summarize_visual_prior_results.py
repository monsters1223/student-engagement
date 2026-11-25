"""Aggregate matched CE/LA results and apply the declared stopping rule."""
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    dest=ROOT/'results/colab_visual_prior_comparison_v1'
    assert read(dest/'verification.json')['status']=='passed'
    cs={s:read(dest/str(s)/'comparison.json') for s in (42,43,44)}
    summary=dict(seeds=[42,43,44],statistics={},paired_deltas={},decision='stop_this_tau1_variant_no_context_combination')
    lines=['# 视觉CE与训练期类别先验调整：结果及阶段决策','',
        '全部种子42/43/44，均值±样本标准差ddof=1；tau固定1，训练目标CE(z+log pi,y)，推理raw z。只用train/validation，无最终测试。','',
        '| 设置 | 总体Macro-F1 | HD Precision | HD Recall | HD F1 | HD平均误报数 |','|---|---:|---:|---:|---:|---:|']
    for mode in ('ce','la'):
        values=[100*c['modes'][mode]['metrics']['overall']['macro_f1'] for c in cs.values()]
        stats=dict(macro_f1=dict(mean=statistics.mean(values),sample_sd=statistics.stdev(values),values=values))
        stats['HD']={key:statistics.mean(100*c['modes'][mode]['metrics']['overall']['per_class'][0][key] for c in cs.values()) for key in ('precision','recall','f1')}
        stats['mean_HD_false_positives']=statistics.mean((d:=c['modes'][mode]['metrics']['overall'])['per_class'][0]['predicted']-d['confusion_matrix_true_rows'][0][0] for c in cs.values())
        summary['statistics'][mode]=stats
        lines.append(f"| {mode} | {stats['macro_f1']['mean']:.2f} ± {stats['macro_f1']['sample_sd']:.2f}% | "+
            ' | '.join(f"{stats['HD'][k]:.2f}%" for k in ('precision','recall','f1'))+f" | {stats['mean_HD_false_positives']:.2f} |")
    lines+=['','| 种子 | CE Macro-F1 | LA Macro-F1 | LA−CE | CE HD F1 | LA HD F1 |','|---|---:|---:|---:|---:|---:|']
    for seed,c in cs.items():
        a=c['modes']['ce']['metrics']['overall'];b=c['modes']['la']['metrics']['overall']
        delta=100*(b['macro_f1']-a['macro_f1'])
        summary['paired_deltas'][str(seed)]=dict(macro_f1=delta,HD_f1=100*(b['per_class'][0]['f1']-a['per_class'][0]['f1']))
        lines.append(f"| {seed} | {a['macro_f1']*100:.2f} | {b['macro_f1']*100:.2f} | {delta:+.2f} | {a['per_class'][0]['f1']*100:.2f} | {b['per_class'][0]['f1']*100:.2f} |")
    lines+=['','## 结论与停止决定','',
        '预先指定的tau=1类别先验调整在三个种子均降低总体Macro-F1与HD F1。HD召回平均提高5.93个百分点，但precision降低17.27个百分点；每种子平均HD误报从18升至40，HD F1从51.27%降至44.50%。不能把召回上升当作少数类识别改善。','',
        '执行实验前约定的停止线：保留这组负结果，不追加tau网格，不把该视觉模型接入上下文门控，不叠加其他损失弥补本次失败。结论只针对当前架构、输入、协议和tau=1，不宣称所有logit adjustment或类别学习方法都无效。','',
        '## 公平比较和核验','',
        '优先比较本轮同训练器、相同初始化/样本顺序/预算/环境的匹配CE。它的60.30±1.98%与历史视觉59.65±0.79%不同，两套训练入口和确定性/线程设置不同；不把本轮LA与历史较低CE比较，也不替换旧上下文实验的参考成绩。','',
        '三个内层ZIP各15个成员的CRC/指纹、全部轮次ID/标签/原始logits/argmax/验证CE/指标/配对差异、早停与最佳选择、best/resume张量、优化器步数及共享初始化通过。各轮总体F1与混淆矩阵由sklearn复算，六组各8条验证样本CPU重放通过。原始logits可独立复算验证CE；未在本地完整重训或全量重放。','',
        '## 下一研究阶段','',
        '当前已有上下文候选的正向证据，标准逆频率加权及本次LA均未解决HD精确率/召回平衡。不能直接据此断言特征、标签或某个模块是唯一瓶颈。下一阶段从局部损失试跑收束到数据/表征与外部验证准备：检查训练可学习性及少数类可分信息的必要证据，推进DAiSEE视觉类别学习接口与CASED按学生二分类协议；不立即生成第三种损失或更多门控包。研究路线和论文贡献需依据实际证据重新定型，而非强行凑两个已成功模块。']
    (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (dest/'视觉类别先验结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
