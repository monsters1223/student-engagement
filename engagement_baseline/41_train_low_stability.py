"""Seed43/44 only: immutable v1 training engine, new output/source signatures."""
import argparse
import importlib
from pathlib import Path

import torch
from filelock import FileLock

engine=importlib.import_module('40_train_low_engagement')
pilot=engine.pilot
ROOT=engine.ROOT
VERSION='cmose_low_stability_controls_v1'
CONFIG='configs/cmose_low_stability_v1.json'
QUALITY='data/low_stability_v1/quality.csv'
CODE=(*engine.CODE,'41_train_low_stability.py','low_stability.py',CONFIG,QUALITY,
      'data/low_stability_v1/quality_manifest.json','tools/verify_low_stability_runs.py',
      'tools/analyze_low_stability.py','tools/plot_low_stability.py','tools/export_low_stability.py')
MODELS=engine.MODELS
ARTIFACTS=engine.ARTIFACTS
make_model=engine.make_model
metrics=engine.metrics
best_epoch=engine.best_epoch
completed=engine.completed
initial_components=engine.initial_components


def population(smoke,seed):
    if seed not in (43,44):raise ValueError('Seed42 is pinned reference, never retrain it')
    cache,ac6,scaler,train,val,cfg,sources,boundaries=engine.population(smoke)
    cfg['seed']=seed
    sources.update({n:pilot.sha256(ROOT/n) for n in CODE})
    return cache,ac6,scaler,train,val,cfg,sources,boundaries


def run(args):
    if args.device!='cuda' and not args.smoke:raise ValueError('Full training requires Colab GPU; CPU only --smoke')
    pilot.SEED=args.seed
    environment=engine.current_environment(args.device)
    if not args.smoke:
        from tools.analyze_low_stability import require_reference_environment
        require_reference_environment(environment)
    cache,ac6,scaler,train,val,cfg,sources,boundaries=population(args.smoke,args.seed)
    signature=dict(version=VERSION,config=cfg,seed=args.seed,model=args.model,device=args.device,
        smoke=args.smoke,environment=environment,sources=sources)
    folder=args.output/str(args.seed)/args.model;folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'.run.lock'),timeout=0):
        engine.guard_directory(folder,signature)
        if completed(folder,signature):print('Verified completed',args.seed,args.model,flush=True);return
        engine.save_json_atomic(folder/'run.json',signature)
        model=make_model(args.seed,args.model)
        def batch(rows):return {k:v.to(args.device) for k,v in pilot.inputs.cmose_batch(cache,ac6,rows,scaler).items()}
        engine.fit(folder,signature,model,train,val,batch,boundaries)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(43,44),required=True);p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--smoke',action='store_true');run(p.parse_args())
