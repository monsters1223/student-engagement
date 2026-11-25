"""Verify all visual CE/LA epochs, raw-logit inference and matched training."""
import argparse
import importlib
import math
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
runner=importlib.import_module('35_train_visual_prior')
pilot=runner.pilot
from cmose_training_io import save_json_atomic
from tools.summarize_emoe_pilot import export_archive, paired_comparison, require


def verify(output,seed,smoke):
    train=pilot.inputs.rows('cmose_group_disjoint','train');val=pilot.inputs.rows('cmose_group_disjoint','validation')
    require((len(train),len(val))==(8180,1870),'Protocol population differs')
    cfg=dict(pilot.read_json(ROOT/'configs/cmose_visual_prior_v1.json'),seed=seed)
    counts=[sum(int(r['label_id'])==c for r in train) for c in range(4)]
    require(counts==cfg['class_counts'] and runner.train_prior(counts).tolist()==cfg['prior_values'],'Training prior differs')
    frozen=pilot.read_json(pilot.inputs.PROTOCOL/'frozen.json')
    require(pilot.sha256(pilot.inputs.PROTOCOL/'cmose_group_disjoint.csv')==frozen['outputs']['cmose_group_disjoint.csv'],'Manifest differs')
    if smoke:
        train,val=pilot.smoke_rows(train,1),pilot.smoke_rows(val,2)
        cfg.update(batch_size=4,max_epochs=2)
    expected_sources=set(runner.CODE)|{'configs/cmose_visual_prior_v1.json',
        'data/protocols/data_evaluation_protocol_v1/frozen.json','data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv',
        'data/cmose_cache/pilot_inputs_v1/cmose_group_disjoint_scaler.json','data/cmose_cache/pilot_inputs_v1/cmose_report.json',
        'data/cmose_cache/audio_text_v1/metadata.json','data/cmose_cache/visual_v1/metadata.json'}
    reports={};predictions={};files={};initial=None;shared=None
    for mode in runner.MODES:
        folder=output/mode;sig=pilot.read_json(folder/'run.json')
        require(sig['config']==cfg and sig['version']==runner.VERSION and sig['seed']==seed and sig['mode']==mode
                and sig['smoke'] is smoke and sig['device'] in ('cpu','cuda'),'Experiment signature differs')
        require(set(sig['sources'])==expected_sources,'Source inventory differs')
        for name,sha in sig['sources'].items():require(pilot.sha256(ROOT/name)==sha,'Source changed: '+name)
        require(runner.completed(folder,sig),'Incomplete run')
        report=pilot.read_json(folder/'validation.json')
        if initial is None:initial=report['initial_sha256'];shared={k:v for k,v in sig.items() if k!='mode'}
        require(initial==report['initial_sha256'] and shared=={k:v for k,v in sig.items() if k!='mode'},'Unmatched initialization/config')
        history=pilot.read_json(folder/'history.json');epochs=pilot.read_json(folder/'predictions_by_epoch.json')
        require(0<len(history)==len(epochs)==report['epochs']<=cfg['max_epochs'],'Epoch counts differ')
        best=0;score=None;stale=0;updates=0
        for e,(row,records) in enumerate(zip(history,epochs)):
            require(stale<cfg['patience'] and row['epoch']==e+1,'Ran beyond early stopping')
            require([r['sample_id'] for r in records]==[r['sample_id'] for r in val],'Validation order/IDs differ')
            losses=[]
            for r,expected in zip(records,val):
                require(type(r['target']) is int and r['target']==int(expected['label_id']),'Label differs')
                require(r['mask']==[True,expected['audio_mask']=='True',expected['text_mask']=='True']
                        and r['modality_state']==expected['modality_state'],'Report slice metadata differs')
                z=r['logits']
                require(len(z)==4 and all(math.isfinite(x) for x in z),'Invalid logits')
                require(type(r['prediction']) is int and r['prediction']==max(range(4),key=lambda i:z[i]),'Inference is not raw-logit argmax')
                peak=max(z);losses.append(peak+math.log(math.fsum(math.exp(x-peak) for x in z))-z[r['target']])
            diag=runner.metrics(records)
            require(diag==row['metrics'],'Recomputed metrics differ')
            require(math.isclose(math.fsum(losses)/len(records),row['validation_loss'],rel_tol=3e-6,abs_tol=3e-6),'Raw validation CE differs')
            ordered=[train[i] for i in np.random.default_rng(seed+e).permutation(len(train))]
            require(row['order_sha256']==pilot.json_digest([r['sample_id'] for r in ordered]),'Train order differs')
            require(len(row['steps'])==math.ceil(len(train)/cfg['batch_size']),'Batch count differs')
            for j,step in enumerate(row['steps']):
                require(step['batch_size']==len(ordered[j*cfg['batch_size']:(j+1)*cfg['batch_size']]),'Batch size differs')
                require(all(math.isfinite(step[k]) and step[k]>=0 for k in ('loss','raw_ce','gradient_l2')),'Invalid loss/gradient')
                if mode=='ce':require(step['loss']==step['raw_ce'],'CE objective differs from raw CE')
            updates+=len(row['steps'])
            for field,key in [('train_loss','loss'),('train_raw_ce','raw_ce')]:
                mean=sum(s[key]*s['batch_size'] for s in row['steps'])/len(train)
                require(abs(row[field]-mean)<1e-10,'Train mean differs')
            require(row['optimizer_updates']==updates,'Update count differs')
            current=(diag['overall']['macro_f1'],diag['overall']['balanced_accuracy'])
            if score is None or current>score:score=current;best=e+1;stale=0
            else:stale+=1
        require(len(history)==cfg['max_epochs'] or stale==cfg['patience'],'Stopped prematurely')
        require(report['best_epoch']==best and report['optimizer_updates']==updates and report['metrics']==history[best-1]['metrics'],'Chosen report differs')
        chosen=pilot.read_json(folder/'validation_predictions.json')
        require(chosen==epochs[best-1],'Best predictions differ')
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        ckpt=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        require(state['signature']==sig==ckpt['signature'] and ckpt['epoch']==best and state['epoch']==len(history)
                and state['best_epoch']==best and state['bad_epochs']==stale and state['optimizer_updates']==updates,'Checkpoint identity differs')
        require(state['history']==history and state['predictions_by_epoch']==epochs and state['initial_sha256']==initial,'Recovery history differs')
        model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
        model.load_state_dict(ckpt['model'],strict=True)
        model.load_state_dict(state['model'],strict=True)
        for name,w in ckpt['model'].items():
            require(torch.isfinite(w).all().item() and torch.equal(w,state['best_model'][name])
                    and torch.isfinite(state['model'][name]).all().item(),'Weight mismatch/nonfinite')
        require(all(int(s['step'])==updates for s in state['optimizer']['state'].values())
                and len(state['optimizer']['state'])==len(list(model.parameters())),'Optimizer steps/parameters differ')
        reports[mode]=report;predictions[mode]=chosen
        for name in (*runner.ARTIFACTS,'validation.json'):files[f'{mode}/{name}']=pilot.sha256(folder/name)
    return dict(version=runner.VERSION,seed=seed,smoke=smoke,train_rows=len(train),validation_rows=len(val),
        modes={m:{k:r[k] for k in ('epochs','best_epoch','optimizer_updates','metrics')} for m,r in reports.items()},
        la_minus_ce=paired_comparison(predictions['la'],predictions['ce']),verified_file_sha256=files)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--archive',type=Path)
    args=p.parse_args();result=verify(args.output,args.seed,args.smoke)
    save_json_atomic(args.output/'comparison.json',result)
    if args.archive:export_archive(args.output,args.archive,dict(result['verified_file_sha256'],**{'comparison.json':pilot.sha256(args.output/'comparison.json')}))
    print('Verified visual CE/LA epochs and raw-logit evaluation.',flush=True)
