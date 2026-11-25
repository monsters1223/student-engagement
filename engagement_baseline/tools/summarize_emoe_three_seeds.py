"""Aggregate audited seed 42/43/44 validation results, retaining all seeds."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    dest=ROOT/'results/colab_emoe_multiseed_comparison_v1'
    assert read(dest/'verification.json')['status']=='passed'
    old=ROOT/'results/colab_emoe_multiepoch_comparison_v1'
    cs={42:read(old/'comparison.json'),**{s:read(dest/str(s)/'comparison.json') for s in (43,44)}}
    envs=[read((old if s==42 else dest/str(s))/m/'validation.json')['signature']['environment'] for s in cs for m in ('uniform','routed')]
    configs=[read((old if s==42 else dest/str(s))/m/'validation.json')['signature']['config'] for s in cs for m in ('uniform','routed')]
    common=lambda c:{k:v for k,v in c.items() if k not in ('version','seed','modes')}
    assert all(common(c)==common(configs[0]) for c in configs)
    result={'seeds':[42,43,44],'environment_equal':all(e==envs[0] for e in envs),'statistics':{},'paired_deltas':{}}
    lines=['# EMOE 三种子验证结果','', '包含全部种子 42/43/44；均值±样本标准差（ddof=1），单位为百分数。正式测试尚未进行。','', '| 设置 | 总体 Macro-F1 | V Macro-F1 | VAT Macro-F1 |','|---|---:|---:|---:|']
    for m in ('uniform','routed'):
        result['statistics'][m]={};texts=[]
        for subset in ('overall','V','V+A+T'):
            vals=[100*(c['modes'][m]['diagnostics']['overall'] if subset=='overall' else c['modes'][m]['diagnostics']['by_mask'][subset])['macro_f1'] for c in cs.values()]
            stat=dict(values=vals,mean=statistics.mean(vals),sample_sd=statistics.stdev(vals))
            result['statistics'][m][subset]=stat;texts.append(f"{stat['mean']:.2f} ± {stat['sample_sd']:.2f}")
        lines.append('| '+m+' | '+' | '.join(texts)+' |')
    lines+=['','| 种子 | 等权总体 | 路由总体 | 路由−等权 | VAT 路由−等权 |','|---|---:|---:|---:|---:|']
    for s,c in cs.items():
        u=c['modes']['uniform']['diagnostics'];r=c['modes']['routed']['diagnostics']
        delta=(r['overall']['macro_f1']-u['overall']['macro_f1'])*100
        vat=(r['by_mask']['V+A+T']['macro_f1']-u['by_mask']['V+A+T']['macro_f1'])*100
        result['paired_deltas'][str(s)]=dict(overall=delta,VAT=vat)
        lines.append(f"| {s} | {u['overall']['macro_f1']*100:.2f} | {r['overall']['macro_f1']*100:.2f} | {delta:+.2f} | {vat:+.2f} |")
    lines+=['','## 结论','', '1. 路由相对等权总体平均 +0.48 个百分点，两个种子升、一个降；不能宣称稳定改善。VAT 平均 -0.18 个百分点，两个降、一个升，之前 seed42 的 VAT 下降并不跨种子一致。','2. HD 召回三个种子均下降：等权 51.11/48.89/48.89%，路由 44.44/35.56/44.44%；平均下降 8.15 个百分点，HD F1 平均从 49.92% 降至 45.30%。最低参与度识别是更一致的薄弱点。','3. HE 召回平均从 47.76% 升至 53.66%，但 seed44 下降；平均 precision 从 68.80% 降至 66.39%。不能概括为全部少数类统一受益。','4. 历史独立视觉总体为 59.65±0.79%，路由高约 0.56 个百分点。其结构、辅助监督与初始化不同，保留为历史参照，不能严格归因于融合。','', '## 核验与边界','', '两个补充种子全部轮次、训练顺序、逐样本指标、选模/早停、最佳及恢复检查点、文件指纹通过；每轮总体 F1 和混淆矩阵由 sklearn 独立复算，各模型抽取 8 条样本 CPU 重放。seed44 routed 第12轮一个路由熵统计存在约5.6e-17尾差，审核仅对平均熵采用1e-12绝对容差，原始数据保持不变。初始化跨本地/Colab不一致，组内共享初始化通过。','', f"三种子导出的环境字段完全一致：{result['environment_equal']}；共同训练配置一致。代码版本因补种子入口不同，模型和训练预算沿用。标准差不是泛化置信区间，不作显著性宣称。仅 uniform/routed 有三种子结果，balance/full 仍为 seed42 开发结果。",'', '## 下一步','', '优先围绕 HD 识别与类别取舍设计单因素实验，保留等权和学习路由作为对照，并用受控验证检查融合对视觉信息的影响。路由平衡、类别平衡及保留视觉信息的改动应分开验证；不同时堆叠机制，不改测试集或按验证子集重新选模。本次完成结果分析，未新增训练或修改模型。']
    (dest/'three_seed_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (dest/'三种子结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
