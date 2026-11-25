"""Compare all audited CE and weighted runs with paired three-seed statistics."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    dest=ROOT/'results/colab_emoe_weighted_comparison_v1'
    assert read(dest/'verification.json')['status']=='passed'
    old={42:read(ROOT/'results/colab_emoe_multiepoch_comparison_v1/comparison.json'),**{s:read(ROOT/f'results/colab_emoe_multiseed_comparison_v1/{s}/comparison.json') for s in (43,44)}}
    new={s:read(dest/str(s)/'comparison.json') for s in (42,43,44)}
    output={'seeds':[42,43,44],'statistics':{},'paired_deltas':{},'environment_matches_ce':True,'initialization_matches_ce':True}
    lines=['# EMOE 类别加权监督：三种子结果','', '包含全部42/43/44，均值±样本标准差ddof=1，百分数。仅train/validation，无最终测试。','', '| 设置 | 总体Macro-F1 | V Macro-F1 | VAT Macro-F1 | HD P/R/F1 | HE P/R/F1 |','|---|---:|---:|---:|---|---|']
    for mode in ('uniform','routed'):
        output['statistics'][mode]={}
        for label,cs in [('CE',old),('weighted',new)]:
            stats={};text=[]
            for subset in ('overall','V','V+A+T'):
                vals=[100*(c['modes'][mode]['diagnostics']['overall'] if subset=='overall' else c['modes'][mode]['diagnostics']['by_mask'][subset])['macro_f1'] for c in cs.values()]
                stats[subset]={'values':vals,'mean':statistics.mean(vals),'sample_sd':statistics.stdev(vals)}
                text.append(f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}")
            for cl in (0,3):
                stats[str(cl)]={k:statistics.mean([100*c['modes'][mode]['diagnostics']['overall']['per_class'][cl][k] for c in cs.values()]) for k in ('precision','recall','f1')}
                text.append('/'.join(f"{stats[str(cl)][k]:.2f}" for k in ('precision','recall','f1')))
            output['statistics'][mode][label]=stats
            lines.append('| '+mode+' '+label+' | '+' | '.join(text)+' |')
    lines+=['','| 种子 | 等权加权−CE | 路由加权−CE |','|---|---:|---:|']
    for seed in (42,43,44):
        delta={m:100*(new[seed]['modes'][m]['diagnostics']['overall']['macro_f1']-old[seed]['modes'][m]['diagnostics']['overall']['macro_f1']) for m in ('uniform','routed')}
        output['paired_deltas'][str(seed)]=delta
        lines.append(f"| {seed} | {delta['uniform']:+.2f} | {delta['routed']:+.2f} |")
        for mode in ('uniform','routed'):
            prev=ROOT/('results/colab_emoe_multiepoch_comparison_v1' if seed==42 else f'results/colab_emoe_multiseed_comparison_v1/{seed}')/mode/'validation.json'
            a=read(prev);b=read(dest/str(seed)/mode/'validation.json')
            output['environment_matches_ce'] &= a['signature']['environment']==b['signature']['environment']
            output['initialization_matches_ce'] &= a['initial_state_sha256']==b['initial_state_sha256']
    lines+=['','## 结论','', '1. routed加权总体为57.84±0.82%，对普通CE的60.21±1.09%下降2.37个百分点，三个种子均下降。HD召回平均+17.04个百分点，精确率-12.60个百分点，HD F1仅约+0.79个百分点。加权主要改变了召回/误报取舍，没有解决整体识别质量问题。','2. routed HE召回提高至66.46%，但精确率降至46.08%，HE F1从59.08%降至54.42%。不同少数类不一定同向受益。','3. uniform加权总体59.18±0.99%，较普通CE均值-0.54个百分点，三个种子均下降；HD召回均值亦未提高。不能把路由组的HD召回变化外推到所有模型。','4. uniform加权的VAT Macro-F1三个种子均提高，均值61.14%→63.92%，但V均值54.87%→53.71%，总体仍下降。存在模态条件之间的取舍，不能只看总体或挑选VAT结果宣称成功。','5. 当前证据不支持把逆频率加权作为有效最终方法，也不能把HD受损简单归结为缺少类别权重。融合与专家同时加权，本轮不能分辨两个监督位置的贡献。','', '## 复核边界','', f"普通CE与本轮对应种子的环境字段一致：{output['environment_matches_ce']}；初始权重指纹一致：{output['initialization_matches_ce']}。各轮排列由冻结种子重建核验，模型和预算一致。不同最佳轮次属于预声明选模规则下的结果，不比较同一训练步的因果效应。",'', '三份内层结果包各17个成员，核验CRC/指纹、所有轮次预测、选模和早停、最佳/恢复权重、优化器步数及对应历史视觉基线；每轮总体F1与混淆矩阵由sklearn复算，六组各8条CPU重放。跨环境浮点熵容差如有触发记录于verification.json；本地初始化重建与Colab不一致已保留说明。','', '## 下一阶段','', '先研究视觉信息在融合中的保留与类别取舍：用受控遮蔽和同一模型的视觉/融合输出诊断，并区分输出头差异、训练表征变化和模态信息作用。在这些诊断基础上再预声明最小结构改动，与普通CE等权/路由保持对照。当前未实现或训练新结构，不增加损失组合或按测试表现筛选方案。']
    (dest/'loss_comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    (dest/'类别监督三种子结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(output,indent=2))
if __name__=='__main__':main()
