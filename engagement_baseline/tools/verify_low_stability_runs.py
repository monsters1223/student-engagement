"""Seed-parameterized evidence verifier; same checks as frozen v1, new signatures."""
import importlib
import math
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
runner=importlib.import_module('41_train_low_stability')
pilot=runner.pilot
from cmose_low_engagement import fuse, probabilities, validate_records
from tools.summarize_emoe_pilot import require

def verify(output, seed, smoke=False):
    _,_,_,train,val,cfg,sources,boundaries=runner.population(smoke,seed)
    reports={};predictions={};files={};shared=None
    for name in runner.MODELS:
        folder=output/name;sig=pilot.read_json(folder/'run.json')
        require(sig['version']==runner.VERSION and sig['config']==cfg and sig['seed']==seed and sig['model']==name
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
            ordered=[train[i] for i in np.random.default_rng(seed+e).permutation(len(train))]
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
        model=runner.make_model(seed,name)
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
    result=dict(version=runner.VERSION,seed=seed,smoke=smoke,train_rows=len(train),validation_rows=len(val),
        models={k:{f:r[f] for f in ('epochs','best_epoch','optimizer_updates','training_views','parameter_count','initial_sha256','initial_components')} for k,r in reports.items()},
        metrics=scores,candidate_conditions=conditions,candidate=all(conditions.values()),expert_complementarity=complement,
        average_minus_coupled=dict(low_ap=avg['low']['ap']-m0['low']['ap'],low_f1=avg['low']['f1']-m0['low']['f1'],hd_low_recall=avg['hd_low_recall']-m0['hd_low_recall']),
        verified_file_sha256=files,cost_note='Average uses two independently trained experts; not equal total compute/parameters to coupled.',
        scope_note='One-seed validation pilot. Majority ratings are not adjudicated truth. No test evaluation or threshold fitting.')
    return result,predictions,paired


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gate',choices=('cpu','cuda'),required=True);a=p.parse_args()
    expected=runner.engine.current_environment(a.gate)
    if a.gate=='cuda':
        from tools.analyze_low_stability import require_reference_environment
        require_reference_environment(expected)
    for seed in (43,44):
        verify(a.output/str(seed),seed,True)
        for name in runner.MODELS:
            sig=pilot.read_json(a.output/str(seed)/name/'run.json')
            require(sig['device']==a.gate and sig['environment']==expected,'Smoke runtime mismatch; run notebook from start')
    print('Six current-runtime smoke models verified.',flush=True)

