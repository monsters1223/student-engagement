"""One bounded HD error audit using existing predictions only; no new training."""
import importlib
import io
import json
import statistics
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
pilot=importlib.import_module('27_train_cmose_emoe_pilot')


def main():
    val=pilot.inputs.rows('cmose_group_disjoint','validation')
    by_id={r['sample_id']:r for r in val}
    hd={r['sample_id'] for r in val if r['label_id']=='0'}
    assert len(val)==1870 and len(hd)==45
    runs={}
    def add(model,seed,records):
        indexed={r['sample_id']:r for r in records}
        assert len(indexed)==len(records)==1870 and set(indexed)==set(by_id)
        assert all(int(by_id[s]['label_id'])==r['target'] for s,r in indexed.items())
        result={}
        for subset in ('all','V','VAT'):
            selected=[r for s,r in indexed.items() if subset=='all' or
                (subset=='V' and by_id[s]['audio_mask']==by_id[s]['text_mask']=='False') or
                (subset=='VAT' and by_id[s]['audio_mask']==by_id[s]['text_mask']=='True')]
            true=[r for r in selected if r['target']==0]
            false=[r for r in selected if r['prediction']==0 and r['target']!=0]
            result[subset]=dict(HD_support=len(true),HD_prediction_counts=[sum(r['prediction']==c for r in true) for c in range(4)],
                false_positives_by_true_class=[sum(r['target']==c for r in false) for c in range(4)],
                reference_gained=None,reference_lost=None)
            if records and ('visual_prediction' in records[0] or 'expert_predictions' in records[0]):
                visual=lambda r:r.get('visual_prediction',r.get('expert_predictions',[None])[0])
                result[subset].update(reference_gained=sum(r['prediction']==0 and visual(r)!=0 for r in true),
                    reference_lost=sum(r['prediction']!=0 and visual(r)==0 for r in true))
        result['wrong_HD_ids']=[s for s in sorted(hd) if indexed[s]['prediction']!=0]
        runs.setdefault(model,{})[str(seed)]=result
    for seed in (42,43,44):
        path=ROOT/f'results/colab_group_disjoint_comparison_v1/{seed}/visual/validation_predictions.json'
        add('visual',seed,pilot.read_json(path))
    with zipfile.ZipFile(ROOT/'results/colab_context_gate_comparison_v1/cmose_context_gate_comparison_v1.zip') as outer:
        for seed in (42,43,44):
            with zipfile.ZipFile(io.BytesIO(outer.read(f'seed{seed}.zip'))) as z:
                for mode in ('full','learned'):
                    add('context_'+mode,seed,json.loads(z.read(mode+'/validation_predictions.json')))
    with zipfile.ZipFile(ROOT/'results/colab_emoe_multiepoch_comparison_v1/cmose_emoe_multiepoch_comparison_v1.zip') as z:
        for mode in ('uniform','routed'):add('EMOE_'+mode,42,json.loads(z.read(mode+'/validation_predictions.json')))
    with zipfile.ZipFile(ROOT/'results/colab_emoe_multiseed_comparison_v1/cmose_emoe_multiseed_comparison_v1.zip') as outer:
        for seed in (43,44):
            with zipfile.ZipFile(io.BytesIO(outer.read(f'seed{seed}.zip'))) as z:
                for mode in ('uniform','routed'):add('EMOE_'+mode,seed,json.loads(z.read(mode+'/validation_predictions.json')))
    lines=['# HD已有预测错误梳理（一次性）','',
        '同一45条HD验证样本，其中自然V34条、VAT11条；每模型三个种子。表中是三种子平均计数，不能把135次预测视为135条独立样本。错分方向不直接证明表征/监督原因。','',
        '| 模型 | HD→HD | HD→DE | HD→EG | HD→HE | 非HD被判HD | 三种子均错的HD数 |','|---|---:|---:|---:|---:|---:|---:|']
    summary={}
    for model,results in runs.items():
        means=[statistics.mean(r['all']['HD_prediction_counts'][c] for r in results.values()) for c in range(4)]
        fp=statistics.mean(sum(r['all']['false_positives_by_true_class']) for r in results.values())
        consistent=set.intersection(*(set(r['wrong_HD_ids']) for r in results.values()))
        summary[model]=dict(mean_HD_predictions=means,mean_false_positives=fp,all_seed_HD_errors=sorted(consistent))
        lines.append('| '+model+' | '+' | '.join(f'{x:.2f}' for x in means)+f' | {fp:.2f} | {len(consistent)} |')
    lines+=['','这份错误表只定位已有失败；不能依据是否错分到邻类，直接断言序数方法必然有效。专家正确而融合错误只证明预测冲突，不证明特征已经被蒸馏或门控删除。现有CMOSE本地无原始视频，不能在当前条件下宣称已核验真实片段的标签语义。']
    out=ROOT/'research/2026-11-24_研究主线重整';out.mkdir(exist_ok=True)
    (out/'HD错误梳理.json').write_text(json.dumps(dict(runs=runs,summary=summary),ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'HD错误梳理.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__=='__main__':main()
