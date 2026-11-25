"""Aggregate all nine audited context-strength results, keeping all seeds."""
import io,json,statistics,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    dest=ROOT/'results/colab_context_gate_comparison_v1'
    assert read(dest/'verification.json')['status'] in ('passed','passed_with_limitations')
    cs={s:read(dest/str(s)/'comparison.json') for s in (42,43,44)}
    stats={};deltas={};gates={}
    lines=['# 视觉参照与上下文门控：三种子结果','', '全体42/43/44；均值±样本标准差ddof=1，百分数。九组均冻结相同种子视觉参考，仅第二阶段训练。仅train/validation，无最终测试。','', '| 设置 | 总体Macro-F1 | VAT Macro-F1 | HD precision/recall/F1均值 | HE precision/recall/F1均值 |','|---|---:|---:|---|---|']
    for mode in ('full','half','learned'):
        stats[mode]={};texts=[]
        for subset in ('overall','VAT','V'):
            values=[100*c['modes'][mode]['metrics'][subset]['fusion']['macro_f1'] for c in cs.values()]
            stats[mode][subset]=dict(values=values,mean=statistics.mean(values),sample_sd=statistics.stdev(values))
            if subset!='V':texts.append(f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}")
        for cl in (0,3):
            stats[mode][str(cl)]={k:statistics.mean(100*c['modes'][mode]['metrics']['overall']['fusion']['per_class'][cl][k] for c in cs.values()) for k in ('precision','recall','f1')}
            texts.append('/'.join(f"{stats[mode][str(cl)][k]:.2f}" for k in ('precision','recall','f1')))
        lines.append('| '+mode+' | '+' | '.join(texts)+' |')
    lines+=['','| 种子 | full总体 | half总体 | learned总体 | learned−half | learned−full |','|---|---:|---:|---:|---:|---:|']
    for s,c in cs.items():
        vals={m:100*c['modes'][m]['metrics']['overall']['fusion']['macro_f1'] for m in ('full','half','learned')}
        deltas[str(s)]={ref:vals['learned']-vals[ref] for ref in ('half','full')}
        lines.append(f"| {s} | {vals['full']:.2f} | {vals['half']:.2f} | {vals['learned']:.2f} | {deltas[str(s)]['half']:+.2f} | {deltas[str(s)]['full']:+.2f} |")
        old=read(ROOT/f'results/colab_standard_controls_comparison_v1/{s}/staged_ce/validation.json')
        assert old['validation']==c['modes']['full']['metrics']['overall']['fusion']
    with zipfile.ZipFile(dest/'cmose_context_gate_comparison_v1.zip') as z:
        for s in (42,43,44):
            with zipfile.ZipFile(io.BytesIO(z.read(f'seed{s}.zip'))) as inner:
                rows=[r for r in json.loads(inner.read('learned/validation_predictions.json')) if all(r['mask'])]
                values=[r['gate'] for r in rows]
                gates[str(s)]=dict(mean=statistics.mean(values),population_sd=statistics.pstdev(values),minimum=min(values),maximum=max(values))
    lines+=['','## 可以支持的判断','', '1. learned总体61.912/60.663/59.994%，三个种子均高于full与half；相对half分别+0.680/+0.581/+0.184个百分点，平均约+0.48；对full分别+0.530/+1.564/+0.260，平均约+0.79。方向比之前路由/类别加权实验一致，但幅度仍不大。','2. learned的VAT Macro-F1为65.410/66.877/62.007%，三个种子都高于full和half。自然V输出按结构保持视觉基线，不能称V识别能力被新门改善。总体F1不等于子集F1的按样本数加权平均。','3. HD相对half：前两个种子正确数不变，仅seed44多对1条；precision三个种子均小幅提高。当前更多是减少HD误报，不能声称稳定解决HD召回不足。HE的收益也非所有种子一致。','4. VAT上的门均值约0.311/0.292/0.330，范围和标准差表明确实随样本变化，不是严格常数。但门分布有变化本身不证明变化有用，也不表示gate是已校准的可靠性概率。','5. 本次full的总体完整指标与历史staged三个种子一致，支持旧对照可以衔接；本轮三组仍以同代码匹配比较为主要证据。','', '## 不能据此声称','', '尚未比较固定0.3等更接近学习门平均值的控制，不能认定动态调节优于所有固定强度；half是预声明对照但不是最优固定强度。仅同一数据集单一划分，只有3种子，标准差不是泛化置信区间。不宣称显著性或创新已成立。EMOE普通路由总体均值60.21%，本候选更高但骨干冻结、分类头、辅助损失及训练阶段不同，不作严格单因素归因。','', '## 核验边界','', '外层三个ZIP及每种子22个成员CRC、内容指纹、所有轮次ID/标签/掩码/gate/指标/配对差异、选模/早停、冻结reference、best/resume一致性、分支优化器步数、共享初始化均通过；各轮总体F1和混淆矩阵用sklearn复算，九组各8条CPU重放通过。','', '原始视觉best.pt字节只在Drive，未包含在返回包，无法本地再次计算其原SHA。核验从返回checkpoint中的reference子状态恢复视觉模型，检查所有best/resume reference张量一致，并对照原1870条视觉预测；原SHA与身份仍由交付清单/Colab校验链记录。没有全量本地重训或全量预测重放，也未由全部logits独立重算validation loss。','', '## 下一步建议','', '先保留本轮全部结果，作为有正向证据的候选。下一轮预声明一个固定g=0.3的三种子控制（它由本轮门均值启发，属于新一轮开发比较，不是预注册最终结论），检查收益是否主要来自整体缩小修正。再考虑对学习门做固定模型内的常数替换或门值打乱诊断，检验样本分配作用，同时承认推理分布偏移。若候选继续成立，再查相关工作并扩展数据/协议和少数类机制；避免直接堆新损失。当前未生成新的实验包。']
    result=dict(seeds=[42,43,44],statistics=stats,learned_deltas=deltas,VAT_gate_distribution=gates,historical_full_metrics_match=True)
    (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (dest/'上下文门控结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
