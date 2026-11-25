"""Paired CE/weighted/sampler on fixed DAiSEE frame features. No test evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from daisee_visual import (ROOT, PROTOCOL, TemporalHead, seed_all, sha256, atomic_json,
    atomic_checkpoint, canonical, manifest_rows, smoke_rows, load_feature, feature_identity)
from cmose_standard_controls import class_weights, epoch_indices
from data_protocol import classification_metrics


def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


def evaluate(model,x,y,rows,batch_size,device):
    model.eval();records=[];loss=0.
    with torch.no_grad():
        for start in range(0,len(y),batch_size):
            z=model(torch.from_numpy(x[start:start+batch_size]).to(device))
            if not z.isfinite().all():raise ValueError('Nonfinite validation logits')
            target=torch.from_numpy(y[start:start+batch_size]).to(device)
            loss+=float(F.cross_entropy(z,target,reduction='sum').cpu())
            prob=z.softmax(1).cpu().tolist()
            for row,p,t in zip(rows[start:start+batch_size],prob,y[start:start+batch_size]):
                records.append({'sample_id':row['sample_id'],'target':int(t),
                                'prediction':int(np.argmax(p)),'probabilities':p})
    metrics=classification_metrics([r['target'] for r in records],[r['prediction'] for r in records])
    return metrics,loss/len(y),records


def train_run(x,y,rows,vx,vy,vrows,config,mode,seed,output,device,provenance,stop_after=None):
    if mode not in ['ce','weighted','sampler']:raise ValueError('Invalid mode')
    if len(set(r['sample_id'] for r in rows))!=len(rows):raise ValueError('Duplicate train ID')
    if set(r['sample_id'] for r in rows)&set(r['sample_id'] for r in vrows):
        raise ValueError('Train/validation ID overlap')
    y=np.asarray(y,dtype=np.int64);vy=np.asarray(vy,dtype=np.int64)
    weights=class_weights(y);counts=np.bincount(y,minlength=4)
    seed_all(seed);torch.set_num_threads(2)
    model=TemporalHead(config['dropout']).to(device)
    initial=state_digest(model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    identity={'config':config,'mode':mode,'seed':seed,'provenance':provenance,
              'train_ids':[r['sample_id'] for r in rows],'validation_ids':[r['sample_id'] for r in vrows],
              'train_counts':counts.tolist(),'class_weights':weights.tolist(),
              'initial_state_sha256':initial,'device_type':str(device),
              'train_labels':y.tolist(),'validation_labels':vy.tolist()}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    last=output/'last.pt';history=[];best=None;best_state=None;best_epoch=0;bad=0;completed_seconds=0.
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        if canonical(ck['identity'])!=canonical(identity):raise ValueError('Run identity differs; refusing resume')
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.to(device)
        history=ck['history'];best=ck['best'];best_state=ck['best_state'];best_epoch=ck['best_epoch'];bad=ck['bad']
        completed_seconds=ck.get('completed_epoch_seconds',0.)
        torch.set_rng_state(ck['rng_cpu'])
        if str(device).startswith('cuda'):torch.cuda.set_rng_state_all(ck['rng_cuda'])
        np.random.set_state(ck['rng_numpy']);random.setstate(ck['rng_python'])
    atomic_json(output/'effective_config.json',identity)
    start_time=time.monotonic()
    for epoch in range(len(history)+1,config['epochs']+1):
        if bad>=config['patience']:break
        epoch_start=time.monotonic()
        model.train();indices=epoch_indices(y,seed,epoch,mode=='sampler')
        batch_size=config['batch_size'];loss_sum=0.;updates=0
        for start in range(0,len(indices),batch_size):
            ix=indices[start:start+batch_size]
            logits=model(torch.from_numpy(x[ix]).to(device))
            target=torch.from_numpy(y[ix]).to(device)
            w=torch.tensor(weights,dtype=torch.float32,device=device) if mode=='weighted' else None
            loss=F.cross_entropy(logits,target,weight=w)
            if not loss.isfinite():raise ValueError('Nonfinite training loss')
            optimizer.zero_grad();loss.backward();optimizer.step()
            loss_sum+=float(loss.detach().cpu())*len(ix);updates+=1
        metrics,val_loss,_=evaluate(model,vx,vy,vrows,batch_size,device)
        score=(metrics['macro_f1'],metrics['balanced_accuracy'] if metrics['balanced_accuracy'] is not None else -1.)
        if best is None or score>tuple(best):
            best=score;best_epoch=epoch;bad=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:bad+=1
        history.append({'epoch':epoch,'updates':updates,'train_loss':loss_sum/len(y),'validation_loss':val_loss,
                        'metrics':metrics,'best_epoch':best_epoch,'bad_epochs':bad,
                        'sampled_class_counts':np.bincount(y[indices],minlength=4).tolist(),
                        'unique_sample_count':len(np.unique(indices))})
        completed_seconds+=time.monotonic()-epoch_start
        checkpoint={'identity':identity,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                    'completed_epoch_seconds':completed_seconds,
                    'history':history,'best':best,'best_state':best_state,'best_epoch':best_epoch,'bad':bad,
                    'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [],
                    'rng_numpy':np.random.get_state(),'rng_python':random.getstate()}
        atomic_checkpoint(last,checkpoint)
        atomic_json(output/'history.json',history)
        print(f'{mode} seed{seed} epoch{epoch}: F1={metrics["macro_f1"]:.4f} best={best_epoch}',flush=True)
        if stop_after is not None and epoch>=stop_after:return None
    if best_state is None:raise ValueError('No completed training epoch')
    model.load_state_dict(best_state)
    metrics,_,records=evaluate(model,vx,vy,vrows,config['batch_size'],device)
    atomic_checkpoint(output/'best.pt',{'identity':identity,'model':best_state,'best_epoch':best_epoch})
    atomic_json(output/'validation_predictions.json',records)
    result={'mode':mode,'seed':seed,'best_epoch':best_epoch,'epochs':len(history),'metrics':metrics}
    atomic_json(output/'result.json',result)
    atomic_json(output/'runtime.json',{'seconds_this_invocation':time.monotonic()-start_time,
                'completed_epoch_seconds_all_invocations':completed_seconds,
                'note':'Includes completed train/validation epochs; interrupted work and extraction/checkpoint IO costs are separate'})
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=p.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Select Colab GPU')
    config=json.loads((ROOT/'configs/daisee_visual_v1.json').read_text())
    if args.smoke:config.update(epochs=2,batch_size=4)
    identity=json.loads((args.cache/'identity.json').read_text())
    if identity['smoke']!=args.smoke:raise ValueError('Smoke/full cache mismatch')
    if identity['config_sha256']!=sha256(ROOT/'configs/daisee_visual_v1.json'):raise ValueError('Config differs from cache')
    if identity['manifest_sha256']!=sha256(PROTOCOL/'daisee_main.csv'):raise ValueError('Protocol differs from cache')
    if identity['implementation']['daisee_visual.py']!=sha256(ROOT/'daisee_visual.py'):raise ValueError('Feature implementation differs')
    if not (args.cache/'complete.json').exists():raise ValueError('Feature extraction incomplete')
    data=[]
    for split,n in [('train',8),('validation',16)]:
        rows=manifest_rows(split)
        if args.smoke:rows=smoke_rows(rows,n)
        features=np.stack([load_feature(args.cache/split/(r['sample_id']+'.npz'),feature_identity(r,identity)) for r in rows])
        data.extend([features,np.array([int(r['label_id']) for r in rows],dtype=np.int64),rows])
    provenance={'cache_identity':identity,'source_sha256':{n:sha256(ROOT/n) for n in
        ['25_train_daisee_colab.py','daisee_visual.py','cmose_standard_controls.py','data_protocol.py']},
        'torch':torch.__version__,'numpy':np.__version__,
        'gpu':torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu','smoke':args.smoke}
    results=[]
    for mode in config['modes']:
        for seed in config['seeds']:
            results.append(train_run(*data,config,mode,seed,args.output/f'{mode}_seed{seed}',args.device,provenance))
    atomic_json(args.output/'summary.json',{'runs':results,'aggregation':[
        {'mode':mode,**{name:{'mean':float(np.mean([r['metrics'][name] for r in results if r['mode']==mode])),
                              'sample_sd':float(np.std([r['metrics'][name] for r in results if r['mode']==mode],ddof=1))}
        for name in ['macro_f1','balanced_accuracy','accuracy','ordinal_mae']}}
        for mode in config['modes']]})


if __name__=='__main__':main()
