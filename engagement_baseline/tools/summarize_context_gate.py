"""Independently verify matched context-gate epochs and frozen references."""
import argparse
import importlib
import math
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
runner=importlib.import_module('33_train_context_gate')
pilot=runner.pilot
from cmose_training_io import save_json_atomic
from tools.summarize_emoe_pilot import export_archive, paired_comparison


def require(ok,message):
    if not ok:raise ValueError(message)


def verify(output,seed,smoke):
    train=pilot.inputs.rows('cmose_group_disjoint','train');val=pilot.inputs.rows('cmose_group_disjoint','validation')
    require((len(train),len(val))==(8180,1870),'Protocol population differs')
    reference,refmeta=runner.load_reference(seed,smoke)
    frozen=pilot.read_json(pilot.inputs.PROTOCOL/'frozen.json')
    require(pilot.sha256(pilot.inputs.PROTOCOL/'cmose_group_disjoint.csv')==frozen['outputs']['cmose_group_disjoint.csv'],'Manifest differs')
    reference_predictions=pilot.read_json(ROOT/f'context_gate_inputs/{seed}/validation_predictions.json')
    ref_by_id={r['sample_id']:r for r in reference_predictions}
    if smoke:train,val=pilot.smoke_rows(train,1),pilot.smoke_rows(val,2)
    reports={};predictions={};files={};initial=None;shared=None
    for mode in runner.MODES:
        folder=output/mode;sig=pilot.read_json(folder/'run.json')
        cfg=dict(pilot.read_json(ROOT/'configs/cmose_context_gate_v1.json'),seed=seed)
        if smoke:cfg.update(batch_size=4,max_epochs=2)
        require(sig['config']==cfg and sig['seed']==seed and sig['mode']==mode and sig['smoke'] is smoke
                and sig['version']==runner.VERSION and sig['reference']==refmeta,'Experiment signature differs')
        require(smoke or sig['device']=='cuda','Full run requires GPU')
        expected_sources=set(runner.CODE)|{'configs/cmose_context_gate_v1.json','context_gate_inputs/references.json',
            'data/protocols/data_evaluation_protocol_v1/frozen.json','data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv',
            'data/cmose_cache/pilot_inputs_v1/cmose_group_disjoint_scaler.json','data/cmose_cache/pilot_inputs_v1/cmose_report.json',
            'data/cmose_cache/audio_text_v1/metadata.json','data/cmose_cache/visual_v1/metadata.json'}
        require(set(sig['sources'])==expected_sources,'Source inventory differs')
        for name,sha in sig['sources'].items():require(pilot.sha256(ROOT/name)==sha,'Source changed: '+name)
        require(runner.completed(folder,sig),'Incomplete run')
        report=pilot.read_json(folder/'validation.json')
        if initial is None:initial=report['initial_sha256'];shared={k:v for k,v in sig.items() if k!='mode'}
        require(initial==report['initial_sha256'] and shared=={k:v for k,v in sig.items() if k!='mode'},'Unmatched initialization/config')
        history=pilot.read_json(folder/'history.json');epochs=pilot.read_json(folder/'predictions_by_epoch.json')
        require(len(history)==len(epochs)==report['epochs'] and 0<len(history)<=cfg['max_epochs'],'Epoch counts differ')
        stale=0;best=0;score=None;updates=0;branch_updates=dict(audio=0,text=0,gate=0)
        for e,(row,records) in enumerate(zip(history,epochs)):
            require(stale<cfg['patience'] and row['epoch']==e+1,'Ran beyond early stopping')
            require([r['sample_id'] for r in records]==[r['sample_id'] for r in val],'Validation IDs/order differ')
            for r,expected in zip(records,val):
                mask=[True,expected['audio_mask']=='True',expected['text_mask']=='True']
                require(r['target']==int(expected['label_id']) and r['mask']==mask and r['modality_state']==expected['modality_state'],'Label/mask/state differs')
                require(type(r['prediction']) is int and 0<=r['prediction']<=3 and type(r['visual_prediction']) is int and 0<=r['visual_prediction']<=3,'Invalid prediction')
                require(math.isfinite(r['gate']) and 0<=r['gate']<=1,'Invalid gate')
                if not any(mask[1:]):require(r['gate']==0 and r['prediction']==r['visual_prediction'],'Visual preservation failed')
                elif mode!='learned':require(r['gate']==(1. if mode=='full' else .5),'Fixed gate differs')
                ref=ref_by_id[r['sample_id']]
                require(ref['target']==r['target'] and ref['prediction']==r['visual_prediction'],'Frozen reference replay differs')
            diag=runner.metrics(records)
            require(diag==row['metrics'],'Recomputed metrics differ')
            require(math.isfinite(row['validation_loss']) and row['validation_loss']>=0,'Invalid validation loss')
            ordered=[train[i] for i in np.random.default_rng(seed+e).permutation(len(train))]
            require(row['order_sha256']==pilot.json_digest([r['sample_id'] for r in ordered]),'Training order differs')
            require(len(row['steps'])==math.ceil(len(train)/cfg['batch_size']),'Epoch batches differ')
            for j,step in enumerate(row['steps']):
                selected=ordered[j*cfg['batch_size']:(j+1)*cfg['batch_size']]
                ac=sum(r['audio_mask']=='True' for r in selected);tx=sum(r['text_mask']=='True' for r in selected)
                n=sum(r['audio_mask']=='True' or r['text_mask']=='True' for r in selected)
                require((step['batch_size'],step['audio_rows'],step['text_rows'],step['context_rows'],step['updated'])==(len(selected),ac,tx,n,n>0),'Batch population/update differs')
                require(math.isfinite(step['loss']) and step['loss']>=0 and math.isfinite(step['gradient_l2']) and step['gradient_l2']>=0,'Invalid loss/gradient')
                if not n:require(step['gradient_l2']==0,'Unexpected gradient without context')
                updates+=int(n>0);branch_updates['audio']+=int(ac>0);branch_updates['text']+=int(tx>0);branch_updates['gate']+=int(n>0)
            mean=sum(s['loss']*s['batch_size'] for s in row['steps'])/len(train)
            require(abs(row['train_loss']-mean)<1e-10 and row['optimizer_updates']==updates,'Training mean/updates differ')
            current=(diag['overall']['fusion']['macro_f1'],diag['overall']['fusion']['balanced_accuracy'])
            if score is None or current>score:score=current;best=e+1;stale=0
            else:stale+=1
        require(len(history)==cfg['max_epochs'] or stale==cfg['patience'],'Stopped prematurely')
        require(report['best_epoch']==best and report['optimizer_updates']==updates and report['metrics']==history[best-1]['metrics'],'Best report differs')
        chosen=pilot.read_json(folder/'validation_predictions.json')
        require(chosen==epochs[best-1],'Best predictions differ')
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        ckpt=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        require(state['signature']==sig==ckpt['signature'] and ckpt['epoch']==best and state['epoch']==len(history)
                and state['best_epoch']==best and state['bad_epochs']==stale and state['optimizer_updates']==updates,'Checkpoint identity differs')
        require(state['history']==history and state['predictions_by_epoch']==epochs and state['initial_sha256']==initial,'Recovery history differs')
        for name,w in ckpt['model'].items():
            require(torch.isfinite(w).all().item() and torch.equal(w,state['best_model'][name]),'Best tensor differs')
        for name,w in reference.state_dict().items():
            require(torch.equal(state['model']['reference.'+name],w) and torch.equal(ckpt['model']['reference.'+name],w),'Frozen reference tensor changed')
        model=runner.ContextGate(reference,mode)
        model.load_state_dict(ckpt['model'],strict=True)
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        ids=state['optimizer']['param_groups'][0]['params']
        require(len(named)==len(ids),'Optimizer parameter set differs')
        for (name,_),i in zip(named,ids):
            actual=int(state['optimizer']['state'].get(i,{}).get('step',0))
            require(actual==branch_updates[name.split('.')[0]],'Optimizer branch step differs: '+name)
        reports[mode]=report;predictions[mode]=chosen
        for name in (*runner.ARTIFACTS,'validation.json'):files[f'{mode}/{name}']=pilot.sha256(folder/name)
    result=dict(version=runner.VERSION,seed=seed,smoke=smoke,train_rows=len(train),validation_rows=len(val),
        modes={m:{k:r[k] for k in ('epochs','best_epoch','optimizer_updates','metrics')} for m,r in reports.items()},paired={})
    for i,mode in enumerate(runner.MODES):
        for ref in runner.MODES[:i]:result['paired'][mode+'_minus_'+ref]=paired_comparison(predictions[mode],predictions[ref])
    result['verified_file_sha256']=files
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--archive',type=Path)
    args=p.parse_args();result=verify(args.output,args.seed,args.smoke)
    save_json_atomic(args.output/'comparison.json',result)
    if args.archive:export_archive(args.output,args.archive,dict(result['verified_file_sha256'],**{'comparison.json':pilot.sha256(args.output/'comparison.json')}))
    print('Verified all context-strength conditions and epochs.',flush=True)
