"""Independently verify all epochs, matched views/budgets and checkpoint states."""
import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
runner=importlib.import_module('37_train_visual_contrastive')
pilot=runner.pilot
from visual_contrastive import mask_choices, positive_statistics, make_projector
from cmose_training_io import save_json_atomic
from tools.summarize_emoe_pilot import export_archive, paired_comparison, require


def verify(output,seed,smoke):
    # Loading verifies frozen manifest, train-only scaler and complete cache hashes.
    _,_,_,train,val,source_hashes=pilot.load_inputs()
    source_hashes.update({n:pilot.sha256(ROOT/n) for n in runner.CODE})
    cfg=dict(pilot.read_json(ROOT/runner.CONFIG),seed=seed)
    require((len(train),len(val))==(8180,1870),'Protocol population differs')
    require([sum(int(r['label_id'])==c for r in train) for c in range(4)]==cfg['class_counts'],'Train counts differ')
    if smoke:
        train,val=pilot.smoke_rows(train,1),pilot.smoke_rows(val,2);cfg.update(batch_size=4,max_epochs=2)
    counts=np.load(ROOT/'data/cmose_cache/visual_v1/chunk_valid_counts.npy',mmap_mode='r',allow_pickle=False)
    reports={};predictions={};files={};initial=None;shared=None;histories={}
    for mode in runner.MODES:
        folder=output/mode;sig=pilot.read_json(folder/'run.json')
        require(sig['version']==runner.VERSION and sig['config']==cfg and sig['seed']==seed and sig['mode']==mode
                and sig['smoke'] is smoke and sig['device'] in ('cpu','cuda'),'Experiment signature differs')
        require(sig['sources']==source_hashes,'Source fingerprint/inventory differs')
        require(runner.completed(folder,sig),'Incomplete run')
        report=pilot.read_json(folder/'validation.json')
        if initial is None:initial=report['initial_sha256'];shared={k:v for k,v in sig.items() if k!='mode'}
        require(report['initial_sha256']==initial and shared=={k:v for k,v in sig.items() if k!='mode'},'Unmatched initialization/config/environment')
        history=pilot.read_json(folder/'history.json');epochs=pilot.read_json(folder/'predictions_by_epoch.json')
        require(len(history)==len(epochs)==report['epochs']==cfg['max_epochs'],'Fixed complete-epoch budget differs')
        updates=0;views_total=0
        for e,(row,records) in enumerate(zip(history,epochs)):
            require(row['epoch']==e+1,'Epoch sequence differs')
            require([r['sample_id'] for r in records]==[r['sample_id'] for r in val],'Validation IDs/order differ')
            losses=[]
            for record,expected in zip(records,val):
                require(type(record['target']) is int and record['target']==int(expected['label_id']),'Label differs')
                require(record['mask']==[True,expected['audio_mask']=='True',expected['text_mask']=='True']
                        and record['modality_state']==expected['modality_state'],'Slice metadata differs')
                z=record['logits']
                require(len(z)==4 and all(math.isfinite(x) for x in z),'Invalid logits')
                require(type(record['prediction']) is int and record['prediction']==max(range(4),key=lambda i:z[i]),'Raw-logit argmax differs')
                peak=max(z);losses.append(peak+math.log(math.fsum(math.exp(x-peak) for x in z))-z[record['target']])
            require(runner.metrics(records)==row['metrics'],'Recomputed metrics differ')
            require(math.isclose(math.fsum(losses)/len(records),row['validation_loss'],rel_tol=3e-6,abs_tol=3e-6),'Raw validation CE differs')
            ordered=[train[i] for i in np.random.default_rng(seed+e).permutation(len(train))]
            require(row['order_sha256']==pilot.json_digest([r['sample_id'] for r in ordered]),'Train order differs')
            require(len(row['steps'])==math.ceil(len(train)/cfg['batch_size']),'Batch count differs')
            augmentation=[]
            for j,step in enumerate(row['steps']):
                selected=ordered[j*cfg['batch_size']:(j+1)*cfg['batch_size']]
                ids=[r['sample_id'] for r in selected];labels=[int(r['label_id']) for r in selected]
                mask=torch.from_numpy(np.asarray(counts[[int(r['cache_index']) for r in selected]])>0)
                choices=mask_choices(mask,ids,seed,e,augment=mode!='ce',probability=cfg['augmentation_probability'])
                augmentation.extend([[sid,choices[0][i],choices[1][i]] for i,sid in enumerate(ids)])
                require(step['batch_size']==len(selected) and step['views']==2*len(selected),'Batch/view count differs')
                require(step['masked_blocks']==sum(k>=0 for view in choices for k in view),'Masked block count differs')
                require(step['positive_statistics']=={str(k):v for k,v in positive_statistics(labels,ids).items()},'Positive accounting differs')
                require(all(math.isfinite(step[k]) and step[k]>=-1e-5 for k in ('loss','raw_ce','supcon','gradient_l2')),'Invalid loss/gradient')
                require(math.isclose(step['loss'],step['raw_ce']+cfg['supcon_weight']*step['supcon'],rel_tol=3e-6,abs_tol=3e-6),'Loss accounting differs')
                if mode!='aug_supcon':require(step['supcon']==0 and step['loss']==step['raw_ce'],'Noncontrastive objective differs')
            require(row['augmentation_sha256']==pilot.json_digest(augmentation),'Augmentation choices differ')
            for field,key in [('train_loss','loss'),('train_raw_ce','raw_ce'),('train_supcon','supcon')]:
                mean=sum(s[key]*s['batch_size'] for s in row['steps'])/len(train)
                require(abs(mean-row[field])<1e-10,'Train mean differs')
            updates+=len(row['steps']);views_total+=2*len(train)
            require(row['optimizer_updates']==updates and row['training_views']==views_total,'Cumulative budget differs')
            require(math.isfinite(row['seconds']) and row['seconds']>0 and row['peak_cuda_bytes']>=0,'Invalid timing/memory')
        best=runner.best_epoch(history)
        require(report['best_epoch']==best and report['optimizer_updates']==updates and report['training_views']==views_total
                and report['metrics']==history[best-1]['metrics'],'Best report/budget differs')
        chosen=pilot.read_json(folder/'validation_predictions.json');require(chosen==epochs[best-1],'Chosen predictions differ')
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        ckpt=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        require(state['signature']==sig==ckpt['signature'] and ckpt['epoch']==best and state['epoch']==len(history)
                and state['best_epoch']==best and state['optimizer_updates']==updates and state['training_views']==views_total,'Checkpoint identity differs')
        require(state['history']==history and state['predictions_by_epoch']==epochs and state['initial_sha256']==initial
                and state['projector_initial_sha256']==report['projector_initial_sha256'],'Recovery metadata differs')
        torch.manual_seed(seed)
        model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
        # Exact initialization reconstruction only in the same Torch version; pairing always checked.
        if sig['environment']['torch']==str(torch.__version__):
            require(pilot.model_digest(model)==initial,'Reconstructed initialization differs')
        model.load_state_dict(ckpt['model'],strict=True);model.load_state_dict(state['model'],strict=True)
        expected_parameters=len(list(model.parameters()))
        for name,w in ckpt['model'].items():
            require(torch.equal(w,state['best_model'][name]) and torch.isfinite(w).all().item()
                    and torch.isfinite(state['model'][name]).all().item(),'Best/resume weight mismatch/nonfinite')
        if mode=='aug_supcon':
            projector=make_projector(seed)
            if sig['environment']['torch']==str(torch.__version__):
                require(report['projector_initial_sha256']==pilot.model_digest(projector),'Projection initialization differs')
            expected_parameters+=len(list(projector.parameters()))
            projector.load_state_dict(ckpt['projector']);projector.load_state_dict(state['projector'])
            for name,w in ckpt['projector'].items():
                require(torch.equal(w,state['best_projector'][name]) and torch.isfinite(w).all().item()
                        and torch.isfinite(state['projector'][name]).all().item(),'Projection weight mismatch/nonfinite')
        else:
            require(ckpt['projector'] is None and state['projector'] is None and state['best_projector'] is None
                    and report['projector_initial_sha256'] is None,'Unexpected projection state')
        require(len(state['optimizer']['state'])==expected_parameters and
                all(int(s['step'])==updates for s in state['optimizer']['state'].values()),'Optimizer steps/parameters differ')
        reports[mode]=report;predictions[mode]=chosen;histories[mode]=history
        for name in (*runner.ARTIFACTS,'validation.json'):files[f'{mode}/{name}']=pilot.sha256(folder/name)
    require([h['augmentation_sha256'] for h in histories['aug_ce']]==[h['augmentation_sha256'] for h in histories['aug_supcon']], 'B/C augmentation mismatch')
    return dict(version=runner.VERSION,seed=seed,smoke=smoke,train_rows=len(train),validation_rows=len(val),
        modes={m:{k:r[k] for k in ('epochs','best_epoch','optimizer_updates','training_views','metrics')} for m,r in reports.items()},
        aug_ce_minus_ce=paired_comparison(predictions['aug_ce'],predictions['ce']),
        aug_supcon_minus_aug_ce=paired_comparison(predictions['aug_supcon'],predictions['aug_ce']),
        verified_file_sha256=files)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--archive',type=Path)
    args=p.parse_args();result=verify(args.output,args.seed,args.smoke)
    save_json_atomic(args.output/'comparison.json',result)
    if args.archive:export_archive(args.output,args.archive,dict(result['verified_file_sha256'],**{'comparison.json':pilot.sha256(args.output/'comparison.json')}))
    print('Verified visual A/B/C epochs, views, objectives, checkpoints and matching.',flush=True)
