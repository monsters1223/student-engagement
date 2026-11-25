"""Compare audited fixed-0.3 control with prior full/half/learned runs."""
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    dest=ROOT/'results/colab_context_gate03_comparison_v1'
    assert read(dest/'verification.json')['status']=='passed_with_limitations'
    previous=ROOT/'results/colab_context_gate_comparison_v1'
    old={s:read(previous/str(s)/'comparison.json') for s in (42,43,44)}
    new={s:read(dest/str(s)/'comparison.json') for s in (42,43,44)}
    result=dict(seeds=[42,43,44],statistics={},paired_learned_minus_fixed03={},
                environments_match=True,initial_states_match=True,training_config_matches=True)
    lines=['# 固定0.3对照：三种子分析','',
        '包含全部42/43/44，均值±样本标准差ddof=1。仅验证，无最终测试。返回签名显示实际运行cuda/Tesla T4，未采用此前讨论的CPU修改，源码指纹与原GPU交付版本一致。','',
        '| 设置 | 总体Macro-F1 | VAT Macro-F1 |','|---|---:|---:|']
    for mode in ('full','half','third','learned'):
        source=new if mode=='third' else old
        result['statistics'][mode]={};text=[]
        for subset in ('overall','VAT'):
            vals=[100*c['modes'][mode]['metrics'][subset]['fusion']['macro_f1'] for c in source.values()]
            stat=dict(values=vals,mean=statistics.mean(vals),sample_sd=statistics.stdev(vals))
            result['statistics'][mode][subset]=stat
            text.append(f"{stat['mean']:.2f} ± {stat['sample_sd']:.2f}")
        lines.append('| '+mode+' | '+' | '.join(text)+' |')
    lines+=['','| 种子 | 固定0.3总体 | 学习门总体 | 学习门−固定0.3 |','|---|---:|---:|---:|']
    for seed in (42,43,44):
        a=new[seed]['modes']['third'];b=old[seed]['modes']['learned']
        lhs=100*b['metrics']['overall']['fusion']['macro_f1'];rhs=100*a['metrics']['overall']['fusion']['macro_f1']
        result['paired_learned_minus_fixed03'][str(seed)]=lhs-rhs
        lines.append(f'| {seed} | {rhs:.2f} | {lhs:.2f} | {lhs-rhs:+.2f} |')
        ra=read(dest/str(seed)/'third/validation.json');rb=read(previous/str(seed)/'learned/validation.json')
        result['environments_match'] &= ra['signature']['environment']==rb['signature']['environment']
        result['initial_states_match'] &= ra['initial_sha256']==rb['initial_sha256']
        normalize=lambda cfg:{k:v for k,v in cfg.items() if k not in ('version','modes','gate')}
        result['training_config_matches'] &= normalize(ra['signature']['config'])==normalize(rb['signature']['config'])
        assert ra['signature']['reference']==rb['signature']['reference']
        assert a['metrics']['V']==b['metrics']['V']
    assert result['environments_match'] and result['initial_states_match'] and result['training_config_matches']
    lines+=['','## 判断','',
        '学习门相对固定0.3总体三个种子分别+0.58/+0.77/+0.60个百分点，均值约+0.65；VAT也三个种子均更高。结合此前固定1和0.5，这支持学习修正幅度的收益不只由平均幅度接近0.3解释。','',
        '它仍不证明优于所有固定强度，也不证明样本级选择是唯一原因：学习门还改变训练期间的投影梯度与优化轨迹。固定0.3由先前门均值启发，是开发阶段追加控制，应如实记录，不能描述为完全独立的最终确认实验。','',
        'HD：seed42学习门与固定0.3的P/R/F1完全相同；seed43正确数相同、学习门减少误报；seed44学习门多对2条。仍不能宣称HD召回三个种子统一改善，整体小幅提升不能代替少数类证据。','',
        '环境字段、起始状态指纹、冻结参考元数据及除版本/模式/门设置外的训练配置与上一轮逐种子一致。各组仅V指标完全一致。不同最佳轮次按既定整体选模规则保留。','',
        '## 核验边界','',
        '三个内层ZIP各8个成员，来源/指纹/全部轮次预测指标/配对差异、早停选模、冻结reference张量、best/resume、分支optimizer步数通过；所有轮次总体F1和混淆矩阵由sklearn重算，各组8条CPU预测重放一致。原始视觉best.pt字节仍只在Drive，未随包返回，无法本地重算其原SHA；参考子状态由返回checkpoint恢复，检查原视觉预测及各保存点一致。没有本地完整训练、全量重放或由完整logits独立重算validation loss。','',
        '## 下一阶段建议','',
        '暂停继续枚举固定强度。保留此候选，先做已有学习门的固定模型诊断：用训练集估计的常数或预先固定常数替换门，以及门分配与预测得失的关联，区分训练作用与推理样本分配作用，同时承认分布偏移。整理相关工作，判断标准标量门/残差上下文融合已有方法覆盖的范围，再决定是否有研究贡献空间。若继续作为方法候选，应预声明另一划分或数据验证，不根据测试调参。本次只归档和分析，无新增训练包。']
    (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (dest/'固定03对照结果分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
