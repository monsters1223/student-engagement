"""Recompute development metrics and selection independently from saved predictions."""
import argparse
import json
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from daisee_visual import ROOT, PROTOCOL, manifest_rows, smoke_rows, atomic_json, sha256, canonical


def close(a,b):
    if isinstance(a,dict):
        if set(a)!=set(b):raise ValueError('Metric keys differ')
        for k in a:close(a[k],b[k])
    elif isinstance(a,list):
        if len(a)!=len(b):raise ValueError('Metric length differs')
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):raise ValueError(f'Metric differs: {a} vs {b}')
    elif a!=b:raise ValueError('Metric value differs')


def recompute(records):
    cm=np.zeros((4,4),dtype=np.int64)
    for r in records:
        t,p=r['target'],r['prediction']
        if t not in range(4) or p not in range(4):raise ValueError('Invalid label')
        prob=np.asarray(r['probabilities'])
        if prob.shape!=(4,) or not np.isfinite(prob).all() or (prob<0).any() or abs(prob.sum()-1)>1e-5:
            raise ValueError('Invalid probabilities')
        if int(prob.argmax())!=p:raise ValueError('Prediction differs from probabilities')
        cm[t,p]+=1
    support=cm.sum(1);predicted=cm.sum(0);prf=[]
    for i in range(4):
        tp=int(cm[i,i]);s=int(support[i]);p=int(predicted[i])
        prf.append({'label':i,'support':s,'predicted':p,'precision':tp/p if p else 0.,
                    'recall':tp/s if s else None,'f1':2*tp/(s+p) if s+p else 0.})
    return {'n':len(records),'accuracy':float(np.trace(cm)/len(records)),
            'macro_f1':sum(r['f1'] for r in prf)/4,
            'balanced_accuracy':sum(r['recall'] for r in prf)/4 if (support>0).all() else None,
            'all_four_classes_present':bool((support>0).all()),
            'ordinal_mae':sum(abs(r['target']-r['prediction']) for r in records)/len(records),
            'confusion_matrix_true_rows':cm.tolist(),'per_class':prf}


def verify(output,smoke=False):
    output=Path(output);summary=json.loads((output/'summary.json').read_text())
    truth=manifest_rows('validation');train=manifest_rows('train')
    if smoke:truth=smoke_rows(truth,16);train=smoke_rows(train,8)
    expected_config=json.loads((ROOT/'configs/daisee_visual_v1.json').read_text())
    if smoke:expected_config.update(epochs=2,batch_size=4)
    expected_sources={n:sha256(ROOT/n) for n in ['25_train_daisee_colab.py','daisee_visual.py',
                       'cmose_standard_controls.py','data_protocol.py']}
    results=[];initial={};common_provenance=None
    for mode in ['ce','weighted','sampler']:
        for seed in [42,43,44]:
            folder=output/f'{mode}_seed{seed}'
            result=json.loads((folder/'result.json').read_text())
            identity=json.loads((folder/'effective_config.json').read_text())
            records=json.loads((folder/'validation_predictions.json').read_text())
            history=json.loads((folder/'history.json').read_text())
            close(identity['config'],expected_config)
            provenance=identity['provenance'];cache=provenance['cache_identity']
            close(provenance['source_sha256'],expected_sources)
            if provenance['smoke']!=smoke or cache['smoke']!=smoke:raise ValueError('Smoke/full identity differs')
            for key,path in [('config_sha256',ROOT/'configs/daisee_visual_v1.json'),
                             ('manifest_sha256',PROTOCOL/'daisee_main.csv'),('protocol_sha256',PROTOCOL/'frozen.json')]:
                if cache[key]!=sha256(path):raise ValueError('Frozen cache source differs: '+key)
            for name in ['daisee_visual.py','24_prepare_daisee_features.py']:
                if cache['implementation'][name]!=sha256(ROOT/name):raise ValueError('Extraction source differs')
            if cache['weights_url']!=expected_config['weights_url']:raise ValueError('Weight URL differs')
            if len(cache['weights_sha256'])!=64 or not cache['weights_sha256'].startswith(expected_config['weight_sha256_prefix']):
                raise ValueError('Weight digest differs')
            if common_provenance is None:common_provenance=canonical(provenance)
            elif common_provenance!=canonical(provenance):raise ValueError('Runs used different provenance/caches')
            if [(r['sample_id'],r['target']) for r in records]!=[(r['sample_id'],int(r['label_id'])) for r in truth]:
                raise ValueError('Validation IDs/labels differ')
            if identity['train_ids']!=[r['sample_id'] for r in train]:raise ValueError('Training IDs differ')
            if identity['train_labels']!=[int(r['label_id']) for r in train]:raise ValueError('Training labels differ')
            if identity['mode']!=mode or identity['seed']!=seed:raise ValueError('Run configuration differs')
            initial.setdefault(seed,identity['initial_state_sha256'])
            if initial[seed]!=identity['initial_state_sha256']:raise ValueError('Paired initial weights differ')
            counts=np.bincount([int(r['label_id']) for r in train],minlength=4)
            close(identity['train_counts'],counts.tolist())
            w=1/counts.astype(float);w/=w.mean();close(identity['class_weights'],w.tolist())
            close(result['metrics'],recompute(records))
            best=None;best_epoch=None;bad=0
            for epoch,h in enumerate(history,1):
                score=(h['metrics']['macro_f1'],h['metrics']['balanced_accuracy'])
                if best is None or score>best:best=score;best_epoch=epoch;bad=0
                else:bad+=1
                if h['epoch']!=epoch or h['best_epoch']!=best_epoch or h['bad_epochs']!=bad:raise ValueError('Selection differs')
                if h['updates']!=math.ceil(len(train)/identity['config']['batch_size']):raise ValueError('Update count differs')
                if sum(h['sampled_class_counts'])!=len(train):raise ValueError('Sampling count differs')
                if mode!='sampler' and h['sampled_class_counts']!=counts.tolist():raise ValueError('CE changed class counts')
                if bad>=identity['config']['patience'] and epoch!=len(history):raise ValueError('Training continued after patience')
            if len(history)!=identity['config']['epochs'] and bad<identity['config']['patience']:raise ValueError('Incomplete training')
            if result['best_epoch']!=best_epoch or result['epochs']!=len(history):raise ValueError('Best epoch differs')
            close(result['metrics'],history[best_epoch-1]['metrics'])
            results.append(result)
    close(summary['runs'],results)
    aggregate=[]
    for mode in ['ce','weighted','sampler']:
        a={'mode':mode}
        for name in ['macro_f1','balanced_accuracy','accuracy','ordinal_mae']:
            values=[r['metrics'][name] for r in results if r['mode']==mode]
            a[name]={'mean':float(np.mean(values)),'sample_sd':float(np.std(values,ddof=1))}
        aggregate.append(a)
    close(summary['aggregation'],aggregate)
    pairs={mode:[{'seed':seed,'macro_f1_delta':next(r['metrics']['macro_f1'] for r in results if r['mode']==mode and r['seed']==seed)-
                   next(r['metrics']['macro_f1'] for r in results if r['mode']=='ce' and r['seed']==seed)} for seed in [42,43,44]]
                   for mode in ['weighted','sampler']}
    report={'status':'passed','runs':len(results),'smoke':smoke,'validation_rows':len(truth),'paired_differences':pairs}
    atomic_json(output/'verification.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();print(json.dumps(verify(args.output,args.smoke),indent=2))
