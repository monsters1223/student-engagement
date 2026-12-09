"""Matched CE comparison of statistics, sampled frames and within-block shuffle."""
import argparse
import importlib
from pathlib import Path

import torch
from filelock import FileLock
from cmose_frame_order import VERSION,MODES,make_model,digest_common
from cmose_frame_inputs import FrameInputs,population
from cmose_training_io import save_json_atomic

engine=importlib.import_module('37_train_visual_contrastive')
pilot=engine.pilot
ROOT=Path(__file__).resolve().parent
CONFIG='configs/cmose_frame_order_v1.json'
CODE=tuple(dict.fromkeys((*engine.CODE,'39_train_frame_order.py','38_prepare_frame_order.py','cmose_frame_order.py',
    'cmose_frame_inputs.py',CONFIG,'tools/summarize_frame_order.py')))


def run(args):
    pilot.SEED=args.seed;environment=pilot.configure(torch.device(args.device))
    cache,ac6,scaler,_,_,sources=pilot.load_inputs()
    train,val=population(args.smoke);cfg=dict(pilot.read_json(ROOT/CONFIG),seed=args.seed)
    if args.smoke:cfg.update(batch_size=4,max_epochs=2)
    model=make_model(args.seed,args.variant)
    batch=FrameInputs(args.inputs,args.smoke,cache,ac6,scaler,args.seed,args.variant,args.device)
    sources.update({n:pilot.sha256(ROOT/n) for n in CODE})
    signature=dict(version=VERSION,config=cfg,mode='ce',variant=args.variant,seed=args.seed,device=args.device,
        smoke=args.smoke,environment=environment,sources=sources,input_metadata_sha256=pilot.sha256(args.inputs/'metadata.json'),
        common_initial_sha256=digest_common(model),parameter_count=sum(p.numel() for p in model.parameters()),
        channels=147 if args.variant=='statistics' else 49,length=20 if args.variant=='statistics' else 160)
    folder=args.output/args.variant;folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'.run.lock'),timeout=0):
        if (folder/'run.json').exists() and pilot.read_json(folder/'run.json')!=signature:
            raise ValueError('Existing run differs; choose new STORE')
        if engine.completed(folder,signature):print('Verified completed',args.variant,flush=True);return
        save_json_atomic(folder/'run.json',signature)
        print('Input variant',args.variant,'parameters',signature['parameter_count'],flush=True)
        engine.fit(folder,signature,model,train,val,batch)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(42,43,44),required=True);p.add_argument('--variant',choices=MODES,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
