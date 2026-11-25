"""Matched two-view visual CE / augmentation CE / joint supervised contrastive.

Fixed complete epochs. Original validation only. Never evaluates test.
"""
import argparse
import importlib
import io
import math
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch.nn import functional as F

from cmose_training_io import atomic_bytes, save_json_atomic
from data_protocol import classification_metrics
from visual_contrastive import MODES, make_projector, make_views, positive_statistics
from visual_contrastive import supervised_contrastive

pilot = importlib.import_module('27_train_cmose_emoe_pilot')
ROOT = Path(__file__).resolve().parent
VERSION = 'cmose_visual_contrastive_v1'
CONFIG = 'configs/cmose_visual_contrastive_v1.json'
CODE = (*pilot.CODE, '37_train_visual_contrastive.py', 'visual_contrastive.py',
        'cmose_training_io.py', 'tools/summarize_visual_contrastive.py',
        'tools/summarize_emoe_pilot.py', 'tools/summarize_visual_contrastive_results.py',
        'configs/baseline_pilot_v1.json', CONFIG)
ARTIFACTS = ('run.json', 'history.json', 'predictions_by_epoch.json',
             'validation_predictions.json', 'best.pt', 'resume.pt')


def save_checkpoint(path, value):
    buffer = io.BytesIO(); torch.save(value, buffer)
    atomic_bytes(path, buffer.getvalue())


def metrics(records):
    def score(rows):
        return classification_metrics([r['target'] for r in rows], [r['prediction'] for r in rows]) if rows else None
    if len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Duplicate validation IDs')
    return dict(overall=score(records), V=score([r for r in records if not any(r['mask'][1:])]),
                VAT=score([r for r in records if all(r['mask'])]),
                VA=score([r for r in records if r['mask']==[True, True, False]]),
                observed_audio=score([r for r in records if r['mask'][1]]),
                by_modality_state={state:score([r for r in records if r['modality_state']==state])
                                   for state in sorted({r['modality_state'] for r in records})})


@torch.inference_mode()
def evaluate(model, rows, batch, size):
    model.eval(); records=[]; loss=0.
    for start in range(0, len(rows), size):
        selected=rows[start:start+size]; data=batch(selected); logits=model(data)
        if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite validation logits')
        loss += F.cross_entropy(logits, data['labels'], reduction='sum').item()
        mask=torch.stack([torch.ones_like(data['audio_mask']),data['audio_mask'],data['text_mask']],1)
        for row,y,p,z,m in zip(selected,data['labels'].tolist(),logits.argmax(1).tolist(),logits.tolist(),mask.tolist()):
            records.append(dict(sample_id=row['sample_id'],target=y,prediction=p,logits=z,mask=m,modality_state=row['modality_state']))
    return records, loss/len(rows)


def best_epoch(history):
    return max(range(len(history)), key=lambda i:(history[i]['metrics']['overall']['macro_f1'],
               history[i]['metrics']['overall']['balanced_accuracy']))+1


def completed(folder, signature):
    if not (folder/'validation.json').exists():return False
    report=pilot.read_json(folder/'validation.json')
    checksum=report.pop('summary_sha256',None)
    if checksum!=pilot.json_digest(report) or report['signature']!=signature or report['status']!='complete':
        raise ValueError('Completed signature changed')
    if set(report['artifact_sha256'])!=set(ARTIFACTS):raise ValueError('Artifact inventory differs')
    for name,sha in report['artifact_sha256'].items():
        if pilot.sha256(folder/name)!=sha:raise ValueError('Completed artifact changed: '+name)
    return True


def cpu_state(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()} if module is not None else None


def fit(folder, signature, model, train, val, batch):
    cfg=signature['config']; device=signature['device']; mode=signature['mode']
    initial=pilot.model_digest(model)
    projector=make_projector(cfg['seed']) if mode=='aug_supcon' else None
    projection_initial=pilot.model_digest(projector) if projector is not None else None
    model.to(device)
    if projector is not None:projector.to(device)
    parameters=list(model.parameters())+(list(projector.parameters()) if projector is not None else [])
    optimizer=torch.optim.AdamW(parameters,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],
                                betas=(.9,.999),eps=1e-8)
    state=dict(signature=signature,initial_sha256=initial,projector_initial_sha256=projection_initial,
               epoch=0,history=[],predictions_by_epoch=[],best_epoch=None,best_model=None,
               best_projector=None,optimizer_updates=0,training_views=0)
    if (folder/'resume.pt').exists():
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        if state['signature']!=signature or state['initial_sha256']!=initial or state['projector_initial_sha256']!=projection_initial:
            raise ValueError('Resume configuration or initialization changed')
        model.load_state_dict(state['model'])
        if projector is not None:projector.load_state_dict(state['projector'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng_cpu'])
        if device=='cuda':torch.cuda.set_rng_state_all(state['rng_cuda'])
        print('Resume completed epoch',state['epoch'],flush=True)
    while state['epoch'] < cfg['max_epochs']:
        epoch=state['epoch']; order=np.random.default_rng(cfg['seed']+epoch).permutation(len(train))
        ordered=[train[i] for i in order]; steps=[]; choices_by_sample=[]; model.train()
        if projector is not None:projector.train()
        if device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        for start in range(0,len(train),cfg['batch_size']):
            selected=ordered[start:start+cfg['batch_size']]; data=batch(selected)
            ids=[r['sample_id'] for r in selected]
            views,choices=make_views(data,ids,cfg['seed'],epoch,augment=mode!='ce',probability=cfg['augmentation_probability'])
            choices_by_sample.extend([[sid,choices[0][i],choices[1][i]] for i,sid in enumerate(ids)])
            optimizer.zero_grad(set_to_none=True)
            h,_=model.visual(views['chunks'],views['i3d'],views['chunk_mask'])
            logits=model.head(h); ce=F.cross_entropy(logits,views['labels'])
            sc=ce.new_zeros(())
            if projector is not None:
                z=F.normalize(projector(h),dim=1,eps=1e-12)
                sc=supervised_contrastive(z,views['labels'],cfg['temperature'])
            loss=ce+cfg['supcon_weight']*sc
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training objective')
            loss.backward()
            norm=math.hypot(*(p.grad.detach().norm().item() for p in parameters if p.grad is not None))
            if not math.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
            optimizer.step(); state['optimizer_updates']+=1; state['training_views']+=2*len(selected)
            # String keys keep torch checkpoint history identical to its JSON export.
            stats={str(k):v for k,v in positive_statistics(data['labels'].tolist(),ids).items()}
            steps.append(dict(batch_size=len(selected),views=2*len(selected),loss=loss.item(),raw_ce=ce.item(),
                              supcon=sc.item(),gradient_l2=norm,positive_statistics=stats,
                              masked_blocks=sum(k>=0 for view in choices for k in view)))
        if device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        pred,val_loss=evaluate(model,val,batch,cfg['batch_size']); diag=metrics(pred)
        state['history'].append(dict(epoch=epoch+1,order_sha256=pilot.json_digest([r['sample_id'] for r in ordered]),
            augmentation_sha256=pilot.json_digest(choices_by_sample),steps=steps,
            train_raw_ce=sum(s['raw_ce']*s['batch_size'] for s in steps)/len(train),
            train_supcon=sum(s['supcon']*s['batch_size'] for s in steps)/len(train),
            train_loss=sum(s['loss']*s['batch_size'] for s in steps)/len(train),validation_loss=val_loss,
            optimizer_updates=state['optimizer_updates'],training_views=state['training_views'],metrics=diag,
            seconds=elapsed,peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0))
        state['predictions_by_epoch'].append(pred); best=best_epoch(state['history'])
        if best==epoch+1:
            state['best_model']=cpu_state(model); state['best_projector']=cpu_state(projector)
        state.update(epoch=epoch+1,best_epoch=best,model=cpu_state(model),projector=cpu_state(projector),
                     optimizer=optimizer.state_dict(),rng_cpu=torch.get_rng_state(),
                     rng_cuda=torch.cuda.get_rng_state_all() if device=='cuda' else [])
        save_checkpoint(folder/'resume.pt',state)
        save_json_atomic(folder/'history.json',state['history'])
        print(mode,'epoch',epoch+1,'F1',diag['overall']['macro_f1'],'best',best,flush=True)
    for name,value in [('history.json',state['history']),('predictions_by_epoch.json',state['predictions_by_epoch']),
                       ('validation_predictions.json',state['predictions_by_epoch'][state['best_epoch']-1])]:
        save_json_atomic(folder/name,value)
    save_checkpoint(folder/'best.pt',dict(signature=signature,epoch=state['best_epoch'],model=state['best_model'],
                                        projector=state['best_projector']))
    report=dict(status='complete',signature=signature,initial_sha256=initial,projector_initial_sha256=projection_initial,
                epochs=state['epoch'],best_epoch=state['best_epoch'],optimizer_updates=state['optimizer_updates'],
                training_views=state['training_views'],metrics=state['history'][state['best_epoch']-1]['metrics'],
                artifact_sha256={n:pilot.sha256(folder/n) for n in ARTIFACTS})
    report['summary_sha256']=pilot.json_digest(report); save_json_atomic(folder/'validation.json',report)
    return report


def run(args):
    pilot.SEED=args.seed; environment=pilot.configure(torch.device(args.device))
    cache,ac6,scaler,train,val,sources=pilot.load_inputs()
    cfg=dict(pilot.read_json(ROOT/CONFIG),seed=args.seed)
    if len(train)!=8180 or len(val)!=1870 or [sum(int(r['label_id'])==c for r in train) for c in range(4)]!=cfg['class_counts']:
        raise ValueError('Frozen training population differs')
    torch.manual_seed(args.seed)
    model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
    if args.smoke:
        train,val=pilot.smoke_rows(train,1),pilot.smoke_rows(val,2)
        cfg.update(batch_size=4,max_epochs=2)
    sources.update({n:pilot.sha256(ROOT/n) for n in CODE})
    signature=dict(version=VERSION,config=cfg,seed=args.seed,mode=args.mode,device=args.device,
                   smoke=args.smoke,environment=environment,sources=sources)
    folder=args.output/args.mode;folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'.run.lock'),timeout=0):
        if (folder/'run.json').exists() and pilot.read_json(folder/'run.json')!=signature:
            raise ValueError('Existing run differs; select a new empty STORE')
        if completed(folder,signature):print('Verified completed',args.mode,flush=True);return
        save_json_atomic(folder/'run.json',signature)
        def batch(rows):
            data=pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
            return {k:v.to(args.device) for k,v in data.items()}
        fit(folder,signature,model,train,val,batch)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
