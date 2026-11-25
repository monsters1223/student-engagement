"""Summarize fixed-checkpoint train/validation generalization gaps."""
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    dest=ROOT/'results/colab_visual_fit_diagnosis_v1'
    assert json.loads((dest/'verification.json').read_text())['status']=='passed'
    c=json.loads((dest/'comparison.json').read_text(encoding='utf-8'))
    summary={}
    lines=['# 固定视觉最佳模型：训练拟合与验证泛化诊断','',
        '2026-11-25。六个已选定的CE/LA最佳checkpoint，不重训、不重新选模、无测试评价。train8180与validation1870均在eval/inference模式推理，关闭dropout。统计为三个种子均值，train/val并非同一批样本，差距不能直接归因为唯一机制。','',
        '| 训练方式 | 评价集合 | 总体Macro-F1 | HD Precision | HD Recall | HD F1 |','|---|---|---:|---:|---:|---:|']
    for mode in ('ce','la'):
        summary[mode]={}
        for split in ('train','validation'):
            rows=[r[split] for n,r in c['runs'].items() if n.endswith('/'+mode)]
            stats=dict(macro_f1=statistics.mean(100*r['metrics']['overall']['macro_f1'] for r in rows),
                HD={k:statistics.mean(100*r['metrics']['overall']['per_class'][0][k] for r in rows) for k in ('precision','recall','f1')},
                per_class_recall=[statistics.mean(100*r['metrics']['overall']['per_class'][cl]['recall'] for r in rows) for cl in range(4)])
            summary[mode][split]=stats
            lines.append(f"| {mode} | {split} | {stats['macro_f1']:.2f}% | "+' | '.join(f"{stats['HD'][k]:.2f}%" for k in ('precision','recall','f1'))+' |')
    lines+=['','## 已回答的问题','',
        '1. 最佳CE模型能拟合相当多训练HD：三个种子训练召回78.48/74.26/95.36%，验证仅48.89/46.67/48.89%。并非完全学不会HD。训练HD的平均真类margin为正，验证CE三个种子均值为负，但margin不是可校准概率。','2. LA能进一步拟合训练HD，训练召回97.47/100/91.56%，验证55.56/51.11/55.56%，精确率仍明显下降。这支持本轮LA只加强训练识别倾向，未解决验证辨识与误报问题。','3. CE的EG召回train95.39%、val88.95%，差距小于HD（82.70%→48.15%）；DE与HE也有明显差距。因此应关注较低支持类别的泛化，而不只聚焦HD单个数字。','',
        '## 不能推出的结论','',
        '训练样本可被拟合不证明现有特征具有足够的泛化信息；模型可能记忆特定模式。当前不能唯一归因为过拟合、类别先验、标签噪声、学生/课堂变化或表征不足。验证集经反复开发和用于选checkpoint，不是独立最终泛化确认集。CMOSE当前组隔离也并非严格跨学生或跨课堂。','',
        '不能拿旧训练日志的整轮train loss直接替代本诊断：前者包含dropout且每批参数在变化，后者是同一个固定checkpoint的eval输出。训练与验证支持数及样本组成不同，不能将它当作同一人群的重测。','',
        '## 本阶段的停止与下一方向','',
        '一次性train/val诊断已完成。停止继续用提升训练HD召回作为目标，不扫tau/门值，不把失败LA接上下文，不立即叠加第三种损失。本轮未新增训练或线性探针拟合。','',
        '下一研究重点是现有视觉表征的泛化能力与类别/数据组分布的证据，而非仅增加类别权重。先形成一个有范围的视觉强基线/表征泛化比较方案，并与已有两阶段上下文候选职责对应；对数据分组和特征变化的解释保持边界。DAiSEE/CASED按既定职责准备，不能把它们当第三/第二完整四分类融合基准或因当前结果不佳任意换划分。当前尚未选定新方法或生成下一轮训练包。','',
        '## 核验','',
        '7成员CRC/清单和来源manifest通过；全部6×(8180+1870)条预测的ID/标签/掩码、raw-logit argmax、逐类指标、CE和真类margin从文件重算一致，sklearn核对总体F1/混淆矩阵。原验证输出与已核验训练结果一致，全部六模型分别8条train与8条val CPU重放通过。仅小样本本地重放，没有全量本地重放、训练或测试评价。']
    (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (dest/'训练验证拟合差距分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
