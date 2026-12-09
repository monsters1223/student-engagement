"""Verify the full pilot evidence and export its fixed fusion and comparisons."""
import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
runner=importlib.import_module('40_train_low_engagement')
pilot=runner.pilot
from cmose_low_engagement import fuse, probabilities, validate_records
from cmose_training_io import atomic_bytes, save_json_atomic, write_csv
from tools.summarize_emoe_pilot import require, export_archive

OUTPUTS=('comparison.json','fusion_predictions.json','paired_cases.csv','pilot_metrics.csv','低参与pilot结果分析.md')


def archive_members():
    return set(OUTPUTS)|{f'{m}/{f}' for m in runner.MODELS for f in (*runner.ARTIFACTS,'validation.json')}


def verify(output, smoke=False):
    _,_,_,train,val,cfg,sources,boundaries=runner.population(smoke)
    reports={};predictions={};files={};shared=None
    for name in runner.MODELS:
        folder=output/name;sig=pilot.read_json(folder/'run.json')
        require(sig['version']==runner.VERSION and sig['config']==cfg and sig['seed']==42 and sig['model']==name
                and sig['smoke'] is smoke and sig['device'] in ('cpu','cuda'),'Experiment signature differs')
        require(smoke or sig['device']=='cuda','Full results require GPU')
        require(sig['sources']==sources,'Source fingerprint/inventory differs')
        rest={k:v for k,v in sig.items() if k!='model'}
        if shared is None:shared=rest
        require(rest==shared,'Environment/config pairing differs')
        require(runner.completed(folder,sig),'Incomplete run')
        report=pilot.read_json(folder/'validation.json');history=pilot.read_json(folder/'history.json')
        epochs=pilot.read_json(folder/'predictions_by_epoch.json')
        require(len(history)==len(epochs)==report['epochs']==cfg['max_epochs'],'Fixed epoch budget differs')
        updates=0;views=0
        for e,(h,records) in enumerate(zip(history,epochs)):
            validate_records(records)
            require(h['epoch']==e+1 and [r['sample_id'] for r in records]==[r['sample_id'] for r in val],'Epoch/validation IDs differ')
            ce=[]
            for r,expected in zip(records,val):
                require(r['target']==int(expected['label_id']) and 'logits' in r and 'probabilities' not in r,'Target/raw logits differ')
                require(r['mask']==[True,expected['audio_mask']=='True',expected['text_mask']=='True'] and r['modality_state']==expected['modality_state'],'Slice metadata differs')
                z=r['logits'];peak=max(z)
                ce.append(peak+math.log(math.fsum(math.exp(v-peak) for v in z))-z[r['target']])
            require(runner.metrics(records,boundaries)==h['metrics'],'Recomputed metrics differ')
            require(math.isclose(math.fsum(ce)/len(ce),h['validation_loss'],abs_tol=3e-6,rel_tol=3e-6),'Raw validation CE differs')
            ordered=[train[i] for i in np.random.default_rng(42+e).permutation(len(train))]
            require(h['order_sha256']==pilot.json_digest([r['sample_id'] for r in ordered]),'Train order differs')
            require(len(h['steps'])==math.ceil(len(train)/cfg['batch_size']),'Batch count differs')
            for j,s in enumerate(h['steps']):
                n=len(ordered[j*cfg['batch_size']:(j+1)*cfg['batch_size']])
                require(s['batch_size']==n and s['views']==2*n,'View/sample count differs')
                require(all(math.isfinite(s[k]) and s[k]>=0 for k in ('raw_ce','gradient_l2')),'Invalid train loss/gradient')
            require(abs(sum(s['raw_ce']*s['batch_size'] for s in h['steps'])/len(train)-h['train_raw_ce'])<1e-10,'Train CE accounting differs')
            updates+=len(h['steps']);views+=2*len(train)
            require(h['optimizer_updates']==updates and h['training_views']==views,'Cumulative budget differs')
            require(math.isfinite(h['seconds']) and h['seconds']>0 and h['peak_cuda_bytes']>=0,'Invalid time/memory')
        best=runner.best_epoch(history)
        require(report['best_epoch']==best and report['optimizer_updates']==updates and report['training_views']==views
                and report['metrics']==history[best-1]['metrics'],'AP best/report differs')
        chosen=pilot.read_json(folder/'validation_predictions.json');require(chosen==epochs[best-1],'Selected predictions differ')
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        ckpt=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        require(state['signature']==sig==ckpt['signature'] and state['epoch']==len(history) and state['best_epoch']==ckpt['epoch']==best
                and state['optimizer_updates']==updates and state['training_views']==views,'Checkpoint identity differs')
        require(state['history']==history and state['predictions_by_epoch']==epochs and state['initial_sha256']==report['initial_sha256']
                and state['initial_components']==report['initial_components'],'Recovery metadata differs')
        model=runner.make_model(42,name)
        if sig['environment']['torch']==str(torch.__version__):
            require(pilot.model_digest(model)==report['initial_sha256'] and runner.initial_components(model,name)==report['initial_components'],'Initial reconstruction differs')
        require(sum(p.numel() for p in model.parameters())==report['parameter_count'],'Parameter count differs')
        model.load_state_dict(ckpt['model'],strict=True);model.load_state_dict(state['model'],strict=True)
        for k,v in ckpt['model'].items():
            require(torch.equal(v,state['best_model'][k]) and torch.isfinite(v).all().item() and torch.isfinite(state['model'][k]).all().item(),'Best/resume weights differ/nonfinite')
        opt=state['optimizer'];require(len(opt['param_groups'])==1,'Optimizer groups differ')
        g=opt['param_groups'][0]
        require(g['lr']==cfg['learning_rate'] and g['weight_decay']==cfg['weight_decay'] and tuple(g['betas'])==(.9,.999) and g['eps']==1e-8,'Optimizer config differs')
        require(len(opt['state'])==len(list(model.parameters())) and all(int(s['step'])==updates for s in opt['state'].values()),'Optimizer update count differs')
        require(all(torch.isfinite(s[k]).all().item() for s in opt['state'].values() for k in ('exp_avg','exp_avg_sq')),'Nonfinite optimizer state')
        reports[name]=report;predictions[name]=chosen
        for f in (*runner.ARTIFACTS,'validation.json'):files[f'{name}/{f}']=pilot.sha256(folder/f)
    require(reports['coupled']['initial_components']['tcn']==reports['openface']['initial_components']['tcn'] and
            reports['coupled']['initial_components']['projection']==reports['i3d']['initial_components']['projection'],'Shared component initial pairing differs')
    predictions['average']=fuse(predictions['i3d'],predictions['openface'])
    scores={k:runner.metrics(v,boundaries) for k,v in predictions.items()}
    m0=scores['coupled']['overall'];avg=scores['average']['overall']
    conditions=dict(ap_above_coupled_and_both_experts=avg['low']['ap']>max(scores[k]['overall']['low']['ap'] for k in runner.MODELS),
                    low_f1_gain_at_least_3pp=avg['low']['f1']-m0['low']['f1']>=cfg['candidate']['low_f1_gain']-1e-12,
                    hd_low_recall_non_decreasing=avg['hd_low_recall']>=m0['hd_low_recall'])
    complement={};paired=[]
    for target_group in ('low','high'):
        counts={k:0 for k in ('both_correct','only_i3d_correct','only_openface_correct','both_wrong')}
        for a,b in zip(predictions['i3d'],predictions['openface']):
            low=a['target']<2
            if low != (target_group=='low'):continue
            ca=(probabilities(a)[:2].sum()>=.5)==low;cb=(probabilities(b)[:2].sum()>=.5)==low
            counts['both_correct' if ca and cb else 'only_i3d_correct' if ca else 'only_openface_correct' if cb else 'both_wrong']+=1
        complement[target_group]=counts
    for rows in zip(*(predictions[k] for k in ('coupled','i3d','openface','average'))):
        ref=rows[0];low=ref['target']<2
        row=dict(sample_id=ref['sample_id'],target=ref['target'],low_target=int(low),rating_boundary=boundaries[ref['sample_id']],modality_state=ref['modality_state'])
        for k,r in zip(('coupled','i3d','openface','average'),rows):
            p=float(probabilities(r)[:2].sum());row[k+'_p_low']=p;row[k+'_low_prediction']=int(p>=.5)
        base=bool(row['coupled_low_prediction']);new=bool(row['average_low_prediction'])
        row['transition']='rescued_FN' if low and not base and new else 'added_FN' if low and base and not new else 'removed_FP' if not low and base and not new else 'added_FP' if not low and not base and new else 'unchanged'
        paired.append(row)
    result=dict(version=runner.VERSION,seed=42,smoke=smoke,train_rows=len(train),validation_rows=len(val),
        models={k:{f:r[f] for f in ('epochs','best_epoch','optimizer_updates','training_views','parameter_count','initial_sha256','initial_components')} for k,r in reports.items()},
        metrics=scores,candidate_conditions=conditions,candidate=all(conditions.values()),expert_complementarity=complement,
        average_minus_coupled=dict(low_ap=avg['low']['ap']-m0['low']['ap'],low_f1=avg['low']['f1']-m0['low']['f1'],hd_low_recall=avg['hd_low_recall']-m0['hd_low_recall']),
        verified_file_sha256=files,cost_note='Average uses two independently trained experts; not equal total compute/parameters to coupled.',
        scope_note='One-seed validation pilot. Majority ratings are not adjudicated truth. No test evaluation or threshold fitting.')
    return result,predictions,paired


def summarize(output,smoke=False,archive=None):
    result,predictions,paired=verify(output,smoke)
    save_json_atomic(output/'comparison.json',result)
    save_json_atomic(output/'fusion_predictions.json',predictions['average'])
    write_csv(output/'paired_cases.csv',paired,list(paired[0]))
    table=[]
    for name in (*runner.MODELS,'average'):
        s=result['metrics'][name]['overall'];r=result['models'].get(name)
        table.append(dict(model=name,ap=s['low']['ap'],precision=s['low']['precision'],recall=s['low']['recall'],f1=s['low']['f1'],
            fp=s['low']['fp'],fn=s['low']['fn'],hd_low_recall=s['hd_low_recall'],hd_four_class_recall=s['hd_four_class_recall'],
            macro_f1=s['four_class']['macro_f1'],best_epoch=r['best_epoch'] if r else 'independent expert bests',
            parameters=r['parameter_count'] if r else sum(result['models'][k]['parameter_count'] for k in ('i3d','openface')),
            training_updates=r['optimizer_updates'] if r else sum(result['models'][k]['optimizer_updates'] for k in ('i3d','openface'))))
    write_csv(output/'pilot_metrics.csv',table,list(table[0]))
    lines=['# 低参与独立分支pilot结果','',('**SMOKE：仅程序检查，不是研究成绩。**' if smoke else 'seed42开发集pilot；尚无多seed或独立确认。'),'',
        f"train={result['train_rows']}，validation={result['validation_rows']}。AP选模，固定0.5操作点；低参与为HD+DE。",'',
        '| 模型 | AP | precision | recall | F1 | FP/FN | HD判低召回 | HD四类召回 | 四类Macro-F1 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['model']} | {r['ap']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['fp']}/{r['fn']} | {r['hd_low_recall']:.4f} | {r['hd_four_class_recall']:.4f} | {r['macro_f1']:.4f} |")
    lines+=['',f"预声明继续候选：{result['candidate']}；条件={result['candidate_conditions']}。这是效用门槛，不是显著性。",'',
        f"固定平均相对耦合差值：{result['average_minus_coupled']}。",'',
        f"专家配对正确性（仅互补上限诊断）：{result['expert_complementarity']}。",'',
        'M1必须与耦合及较好单专家比较；只超过较弱专家不能称融合有效。配对挽回/新增FN及FP见paired_cases.csv。',
        'V/VAT、其他可用性及评分边界切片见comparison.json；无阳性/阴性时AP为null，无HD时HD召回为null。主表保留全部验证样本，不因争议剔除。','',
        '平均模型消耗两个专家的训练与推理成本，参数/更新数见pilot_metrics.csv；不声称等总算力。',
        '若未达条件，不搜阈值、不加loss/gate；先区分单源能力、融合取舍与配对错误。不得将pilot上升或多数评分当稳定性/标签真值。']
    atomic_bytes(output/'低参与pilot结果分析.md',('\n'.join(lines)+'\n').encode('utf-8'))
    if archive:
        hashes=dict(result['verified_file_sha256']);hashes.update({n:pilot.sha256(output/n) for n in OUTPUTS})
        export_archive(output,archive,hashes)
    return result


def require_smoke_environment(output, device):
    expected=runner.current_environment(device)
    for name in runner.MODELS:
        sig=pilot.read_json(output/name/'run.json')
        require(sig['smoke'] is True and sig['device']==device and sig['environment']==expected,
                'Smoke environment differs from current training runtime; rerun notebook from the start')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--archive',type=Path)
    p.add_argument('--require-device',choices=('cpu','cuda'))
    a=p.parse_args()
    if a.require_device:
        require(a.smoke,'Runtime smoke check requires --smoke');require_smoke_environment(a.output,a.require_device)
    r=summarize(a.output,a.smoke,a.archive)
    print('Verified low pilot:',r['train_rows'],r['validation_rows'],'smoke='+str(a.smoke),flush=True)
