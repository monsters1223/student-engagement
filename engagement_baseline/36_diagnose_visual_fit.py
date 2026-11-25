"""Fixed best-model train/validation diagnosis; no training or test split."""
import argparse
import importlib
import math
from pathlib import Path
import torch
from cmose_training_io import save_json_atomic
from tools.summarize_emoe_pilot import export_archive

runner=importlib.import_module('35_train_visual_prior')
pilot=runner.pilot
ROOT=Path(__file__).resolve().parent


def diagnostics(records):
    by_class={}
    for c in range(4):
        selected=[r for r in records if r['target']==c]
        losses=[];margins=[]
        for r in selected:
            z=r['logits'];peak=max(z)
            losses.append(peak+math.log(math.fsum(math.exp(x-peak) for x in z))-z[c])
            margins.append(z[c]-max(x for j,x in enumerate(z) if j!=c))
        by_class[str(c)]=dict(n=len(selected),mean_raw_ce=math.fsum(losses)/len(losses) if losses else None,
            mean_true_class_margin=math.fsum(margins)/len(margins) if margins else None)
    return dict(metrics=runner.metrics(records),class_diagnostics=by_class)


@torch.inference_mode()
def run(args):
    environment=pilot.configure(torch.device(args.device))
    manifest=pilot.read_json(ROOT/'visual_fit_inputs/manifest.json')
    for name,sha in manifest['files'].items():
        if pilot.sha256(ROOT/name)!=sha:raise ValueError('Packaged model/source changed: '+name)
    cache,ac6,scaler,train,val,_=pilot.load_inputs()
    if args.smoke:train,val=pilot.smoke_rows(train,1),pilot.smoke_rows(val,1)
    args.output.mkdir(parents=True,exist_ok=True)
    result=dict(version='cmose_visual_fit_diagnosis_v1',smoke=args.smoke,environment=environment,
        input_manifest=manifest,train_ids=[r['sample_id'] for r in train],validation_ids=[r['sample_id'] for r in val],runs={})
    def batch(rows):return {k:v.to(args.device) for k,v in pilot.inputs.cmose_batch(cache,ac6,rows,scaler).items()}
    for seed in (42,43,44):
        for mode in ('ce','la'):
            folder=ROOT/f'visual_fit_inputs/{seed}/{mode}'
            report=pilot.read_json(folder/'validation.json')
            state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
            if state['signature']!=report['signature'] or state['epoch']!=report['best_epoch']:
                raise ValueError('Checkpoint identity differs')
            if report['signature']['seed']!=seed or report['signature']['mode']!=mode or report['signature']['smoke']:
                raise ValueError('Wrong source experiment')
            for name,sha in report['signature']['sources'].items():
                if pilot.sha256(ROOT/name)!=sha:raise ValueError('Training source differs: '+name)
            model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual').to(args.device)
            model.load_state_dict(state['model'],strict=True)
            validation,loss=runner.evaluate(model,val,batch,32)
            reference={r['sample_id']:r for r in pilot.read_json(folder/'validation_predictions.json')}
            for r in validation:
                ref=reference[r['sample_id']]
                if any(r[k]!=ref[k] for k in ('target','prediction','mask')):raise ValueError('Validation replay differs')
                if not torch.allclose(torch.tensor(r['logits']),torch.tensor(ref['logits']),rtol=1e-4,atol=1e-4):
                    raise ValueError('Raw validation logits differ')
            training,train_loss=runner.evaluate(model,train,batch,32)
            name=f'{seed}/{mode}';out=args.output/name;out.mkdir(parents=True,exist_ok=True)
            save_json_atomic(out/'predictions.json',dict(train=training,validation=validation))
            result['runs'][name]=dict(best_epoch=state['epoch'],checkpoint_sha256=pilot.sha256(folder/'best.pt'),
                validation_replay_matches=True,train=dict(raw_ce=train_loss,**diagnostics(training)),
                validation=dict(raw_ce=loss,**diagnostics(validation)))
            print(seed,mode,'train HD',result['runs'][name]['train']['metrics']['overall']['per_class'][0],
                  'val HD',result['runs'][name]['validation']['metrics']['overall']['per_class'][0],flush=True)
    save_json_atomic(args.output/'comparison.json',result)
    hashes={p.relative_to(args.output).as_posix():pilot.sha256(p) for p in args.output.rglob('*.json')}
    export_archive(args.output,args.archive,hashes)
    print('Fixed-model train/validation diagnosis exported; no training performed.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
