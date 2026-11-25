"""Summarize audited gate replacement on fixed checkpoints."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    dest=ROOT/'results/colab_emoe_gate_diagnosis_v1'
    assert json.loads((dest/'verification.json').read_text())['status']=='passed'
    c=json.loads((dest/'comparison.json').read_text(encoding='utf-8'))
    lines=['# 固定路由模型：门控替换诊断','', '同一424条VAT验证样本，固定42/43/44普通CE路由最佳模型；只改变推理权重或输入，无训练、重新选模和测试评价。','', '| 种子 | 原学习门控VAT F1 | 强制等权VAT F1 | 等权−学习门控 | 仅V融合头F1 |','|---|---:|---:|---:|---:|']
    stats={};deltas=[]
    for s in (42,43,44):
        r=c['runs'][f'{s}/routed'];m=r['metrics']
        vals=[100*m[k]['fusion']['macro_f1'] for k in ('VAT','VAT_uniform','V')]
        deltas.append(vals[1]-vals[0]);lines.append(f"| {s} | {vals[0]:.2f} | {vals[1]:.2f} | {vals[1]-vals[0]:+.2f} | {vals[2]:.2f} |")
        # Same VAT/V intervention as previous diagnosis must reproduce its predictions.
        old=ROOT/f'results/colab_emoe_diagnosis_v1/{s}/routed/predictions.json'
        a=json.loads(old.read_text());b=json.loads((dest/f'{s}/routed/predictions.json').read_text())
        for k in ('VAT','V'):
            assert len(a[k])==len(b[k])==424
            for x,y in zip(a[k],b[k]):
                assert all(x[f]==y[f] for f in ('sample_id','target','prediction','expert_predictions','mask'))
    for k in ('VAT','VAT_uniform','V'):
        vals=[100*c['runs'][f'{s}/routed']['metrics'][k]['fusion']['macro_f1'] for s in (42,43,44)]
        stats[k]=dict(mean=statistics.mean(vals),sample_sd=statistics.stdev(vals),values=vals)
    lines+=['',f"原门控三种子均值{stats['VAT']['mean']:.2f}%，强制等权{stats['VAT_uniform']['mean']:.2f}%，平均变化{statistics.mean(deltas):+.2f}个百分点。",'', '## 逐类发现','', '强制等权时，HD召回三个种子均从54.55%降至45.45%，即每种子少识别对1条（HD支持仅11条）。DE召回分别32.08→11.32%、30.19→5.66%、47.17→24.53%；HE召回则分别67.31→71.15%、67.31→74.04%、65.38→70.19%，伴随HE预测数量增加。等权并未修复最低参与度识别，反而进一步加剧部分类别取舍。','', '## 与上一轮合并理解','', '重新训练的等权模型与路由模型，不仅门控不同，其编码器与融合头也共同适应不同训练方式。之前等权模型中上下文可重复帮助HD，不意味着把路由模型推理门控直接改为等权也会改善。当前结果恰好显示这种区别。','', '在固定已学表征和融合头下，原门控三个种子均优于均匀替换。因此不支持简单归因于“路由偏斜，强制均分即可修复”；但不证明原门控是最优，更不证明学习路由在重新训练比较中有稳定优势。推理替换分布可能偏离训练分布，不能据此宣称一般因果结论。','', '## 核验','', '4个成员CRC/清单、包来源与检查点指纹通过；全424个ID、标签、掩码、均匀权重和专家预测不变检查通过；全部指标与配对得失重算一致。原VAT预测匹配训练导出，VAT/V结果亦匹配上一轮输入遮蔽诊断。三模型三条件各8条CPU预测重放通过。未独立重算loss（无logits）、未全量本地重放。','', '## 下一阶段建议','', '暂停继续做简单的推理门控替换或单个损失系数试跑。当前应形成可训练的视觉参照/上下文增量融合候选，与已有普通CE对照比较；设计时明确视觉主预测、上下文修正及仅V条件的输出定义，并评估是否冻结视觉参照以避免把预训练成本或结构变化混入比较。先明确机制假设，再做必要消融和三种子检验。缺失模态补全或智能体尚无直接证据优先。当前只完成诊断，尚未选定或实现该新结构。']
    (dest/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    (dest/'门控诊断结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
