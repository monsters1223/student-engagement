"""Seed42 low-engagement pilot. Full epochs on Colab GPU; CPU smoke only."""
import argparse
import csv
import importlib
import io
import math
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch.nn import functional as F

from cmose_low_engagement import MODELS, best_epoch, make_model, metrics
from cmose_training_io import atomic_bytes, save_json_atomic

pilot = importlib.import_module('27_train_cmose_emoe_pilot')
ROOT = Path(__file__).resolve().parent
VERSION = 'cmose_low_engagement_pilot_v1'
CONFIG = 'configs/cmose_low_engagement_pilot_v1.json'
BOUNDARY = 'research/2026-11-30_低参与边界核查/validation_boundary_cases.csv'
CODE = (*pilot.CODE, '40_train_low_engagement.py', 'cmose_low_engagement.py',
        'cmose_training_io.py', 'tools/summarize_low_engagement.py',
        'tools/audit_low_engagement_download.py', 'tools/summarize_emoe_pilot.py',
        'configs/baseline_pilot_v1.json', CONFIG, BOUNDARY)
ARTIFACTS = ('run.json', 'history.json', 'predictions_by_epoch.json',
             'validation_predictions.json', 'best.pt', 'resume.pt')


def save_checkpoint(path, value):
    buffer = io.BytesIO(); torch.save(value, buffer)
    atomic_bytes(path, buffer.getvalue())


def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def initial_components(model, name):
    return {k:pilot.model_digest(v) for k,v in
        ({'tcn':model.visual.tcn,'projection':model.visual.i3d_projection} if name=='coupled' else
         {'projection':model.projection} if name=='i3d' else {'tcn':model.tcn}).items()}


def boundary_states(val):
    with (ROOT/BOUNDARY).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1870 or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Boundary audit population differs')
    byid = {r['sample_id']:r for r in rows}
    for row in val:
        ref = byid[row['sample_id']]
        if ref['label_id'] != row['label_id']:
            raise ValueError('Boundary label differs')
    return {r['sample_id']:r['binary_state'] for r in rows}


def population(smoke):
    cache, ac6, scaler, train, val, sources = pilot.load_inputs()
    cfg = pilot.read_json(ROOT/CONFIG)
    if (len(train),len(val)) != (8180,1870) or [sum(int(r['label_id'])==c for r in train) for c in range(4)] != cfg['class_counts']:
        raise ValueError('Frozen population differs')
    states = boundary_states(val)
    if smoke:
        train, val = pilot.smoke_rows(train,1), pilot.smoke_rows(val,2)
        cfg.update(batch_size=4, max_epochs=2)
    sources.update({n:pilot.sha256(ROOT/n) for n in CODE})
    return cache, ac6, scaler, train, val, cfg, sources, states


def guard_directory(folder, signature):
    if (folder/'run.json').exists():
        if pilot.read_json(folder/'run.json') != signature:
            raise ValueError('Existing run differs; select a new empty STORE')
    elif any(p.name != '.run.lock' for p in folder.iterdir()):
        raise ValueError('Unrecognized nonempty output directory; refusing overwrite')


def completed(folder, signature):
    if not (folder/'validation.json').exists():return False
    report = pilot.read_json(folder/'validation.json')
    checksum = report.pop('summary_sha256',None)
    if checksum != pilot.json_digest(report) or report['signature'] != signature or report['status'] != 'complete':
        raise ValueError('Completed signature changed')
    if set(report['artifact_sha256']) != set(ARTIFACTS):raise ValueError('Artifact inventory differs')
    for name, sha in report['artifact_sha256'].items():
        if pilot.sha256(folder/name) != sha:raise ValueError('Completed artifact changed: '+name)
    return True


@torch.inference_mode()
def evaluate(model, rows, batch, size):
    model.eval(); records = []; loss = 0.
    for start in range(0,len(rows),size):
        selected = rows[start:start+size]; data = batch(selected); logits = model(data)
        if logits.shape != (len(selected),4) or not torch.isfinite(logits).all():
            raise FloatingPointError('Invalid validation logits')
        loss += F.cross_entropy(logits,data['labels'],reduction='sum').item()
        for row,y,p,z in zip(selected,data['labels'].tolist(),logits.argmax(1).tolist(),logits.tolist()):
            records.append(dict(sample_id=row['sample_id'], target=y, prediction=p, logits=z,
                mask=[True,row['audio_mask']=='True',row['text_mask']=='True'],modality_state=row['modality_state']))
    return records, loss/len(rows)


def fit(folder, signature, model, train, val, batch, boundaries=None):
    cfg = signature['config']; device = signature['device']
    initial = pilot.model_digest(model); components = initial_components(model,signature['model']); model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], betas=(.9,.999),eps=1e-8)
    state = dict(signature=signature, initial_sha256=initial, initial_components=components, epoch=0, history=[], predictions_by_epoch=[],
                 best_epoch=None, best_model=None, optimizer_updates=0, training_views=0)
    if (folder/'resume.pt').exists():
        state = torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        if state['signature'] != signature or state['initial_sha256'] != initial or state['initial_components'] != components:
            raise ValueError('Resume configuration or initialization changed')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng_cpu'])
        if device == 'cuda':torch.cuda.set_rng_state_all(state['rng_cuda'])
        print('Resume completed epoch',state['epoch'],flush=True)
    while state['epoch'] < cfg['max_epochs']:
        epoch = state['epoch']; ordered = [train[i] for i in np.random.default_rng(cfg['seed']+epoch).permutation(len(train))]
        steps = []; model.train()
        if device == 'cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for start in range(0,len(train),cfg['batch_size']):
            selected = ordered[start:start+cfg['batch_size']]; data = batch(selected)
            # Only source tensors and labels cross the training interface.
            keys = ('i3d','labels') if signature['model'] == 'i3d' else ('chunks','chunk_mask','labels') if signature['model'] == 'openface' else ('chunks','i3d','chunk_mask','labels')
            views = {k:torch.cat([data[k],data[k]],0) for k in keys}
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(views),views['labels'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite CE')
            loss.backward()
            norm = math.hypot(*(p.grad.detach().norm().item() for p in model.parameters() if p.grad is not None))
            if not math.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
            optimizer.step();state['optimizer_updates']+=1;state['training_views']+=2*len(selected)
            steps.append(dict(batch_size=len(selected),views=2*len(selected),raw_ce=loss.item(),gradient_l2=norm))
        if device == 'cuda':torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
        pred, val_loss = evaluate(model,val,batch,cfg['batch_size']); diag = metrics(pred,boundaries)
        state['history'].append(dict(epoch=epoch+1, order_sha256=pilot.json_digest([r['sample_id'] for r in ordered]),
            steps=steps, train_raw_ce=sum(s['raw_ce']*s['batch_size'] for s in steps)/len(train),
            validation_loss=val_loss,optimizer_updates=state['optimizer_updates'],training_views=state['training_views'],
            metrics=diag,seconds=elapsed,peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0))
        state['predictions_by_epoch'].append(pred); best = best_epoch(state['history'])
        if best == epoch+1:state['best_model'] = cpu_state(model)
        state.update(epoch=epoch+1,best_epoch=best,model=cpu_state(model),optimizer=optimizer.state_dict(),
                     rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all() if device=='cuda' else [])
        save_checkpoint(folder/'resume.pt',state);save_json_atomic(folder/'history.json',state['history'])
        print(signature['model'],'epoch',epoch+1,'low AP',diag['overall']['low']['ap'],'best',best,flush=True)
    for name,value in [('history.json',state['history']),('predictions_by_epoch.json',state['predictions_by_epoch']),
                       ('validation_predictions.json',state['predictions_by_epoch'][state['best_epoch']-1])]:
        save_json_atomic(folder/name,value)
    save_checkpoint(folder/'best.pt',dict(signature=signature,epoch=state['best_epoch'],model=state['best_model']))
    report = dict(status='complete',signature=signature,initial_sha256=initial,initial_components=components,
        parameter_count=sum(p.numel() for p in model.parameters()),epochs=state['epoch'],best_epoch=state['best_epoch'],
        optimizer_updates=state['optimizer_updates'],training_views=state['training_views'],
        metrics=state['history'][state['best_epoch']-1]['metrics'],artifact_sha256={n:pilot.sha256(folder/n) for n in ARTIFACTS})
    report['summary_sha256'] = pilot.json_digest(report);save_json_atomic(folder/'validation.json',report)
    return report


def current_environment(device):
    environment = pilot.configure(torch.device(device))
    import sklearn
    environment['sklearn'] = sklearn.__version__
    return environment


def run(args):
    if args.device != 'cuda' and not args.smoke:raise ValueError('Full training requires Colab GPU; CPU only --smoke')
    environment = current_environment(args.device)
    cache, ac6, scaler, train, val, cfg, sources, boundaries = population(args.smoke)
    signature = dict(version=VERSION,config=cfg,seed=42,model=args.model,device=args.device,
                     smoke=args.smoke,environment=environment,sources=sources)
    folder = args.output/args.model; folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'.run.lock'),timeout=0):
        guard_directory(folder,signature)
        if completed(folder,signature):print('Verified completed',args.model,flush=True);return
        save_json_atomic(folder/'run.json',signature)
        model = make_model(42,args.model)
        def batch(rows):
            return {k:v.to(args.device) for k,v in pilot.inputs.cmose_batch(cache,ac6,rows,scaler).items()}
        fit(folder,signature,model,train,val,batch,boundaries)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
