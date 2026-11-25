"""Matched frozen-reference context strength experiment; GPU full runs only."""
import argparse
import importlib
import io
import math
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch.nn import functional as F
from cmose_context_gate03 import ContextGate, MODES
from cmose_training_io import atomic_bytes, save_json_atomic
from data_protocol import classification_metrics

pilot = importlib.import_module('27_train_cmose_emoe_pilot')
ROOT = Path(__file__).resolve().parent
VERSION = 'cmose_context_gate03_v1'
CODE = (*pilot.CODE, '34_train_context_gate03.py', 'cmose_context_gate03.py',
        'cmose_training_io.py', 'tools/summarize_context_gate03.py')
ARTIFACTS = ('run.json','history.json','predictions_by_epoch.json','validation_predictions.json','best.pt','resume.pt')


def save_checkpoint(path, value):
    data = io.BytesIO()
    torch.save(value, data)
    atomic_bytes(path, data.getvalue())


def load_reference(seed, smoke):
    metadata = pilot.read_json(ROOT/'context_gate_inputs/references.json')[str(seed)]
    if metadata.get('smoke_fixture') and not smoke:
        raise ValueError('Synthetic local fixture cannot be used for full training')
    prediction_path=ROOT/f'context_gate_inputs/{seed}/validation_predictions.json'
    if pilot.sha256(prediction_path)!=metadata['prediction_sha256']:
        raise ValueError('Reference predictions changed')
    path = ROOT/f'context_gate_inputs/{seed}/best.pt'
    if pilot.sha256(path) != metadata['sha256']:
        raise ValueError('Visual reference checksum differs')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['signature'] != metadata['signature'] or state['epoch'] != metadata['epoch']:
        raise ValueError('Visual reference identity differs')
    if not metadata.get('smoke_fixture'):
        sig=state['signature']
        if sig['seed']!=seed or sig['mode']!='visual' or sig['smoke'] or sig['protocol']!='cmose_group_disjoint':
            raise ValueError('Wrong reference protocol/seed')
        if sig['protocol_manifest_sha256']!=pilot.sha256(pilot.inputs.PROTOCOL/'cmose_group_disjoint.csv'):
            raise ValueError('Reference population differs')
        for name in ('18_prepare_baseline_inputs.py','cmose_visual.py','cmose_audio_text.py','data_protocol.py'):
            if sig['source_sha256'][name]!=pilot.sha256(ROOT/name):
                raise ValueError('Reference input/model implementation changed')
    config = pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone']
    reference = pilot.inputs.CMOSEPilot(config, 'visual')
    reference.load_state_dict(state['model'], strict=True)
    return reference, metadata


def metrics(records):
    ids = [r['sample_id'] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate prediction IDs')
    def score(rows, key='prediction'):
        return classification_metrics([r['target'] for r in rows],[r[key] for r in rows]) if rows else None
    subsets = dict(overall=records,
        V=[r for r in records if not any(r['mask'][1:])],
        VAT=[r for r in records if all(r['mask'])],
        VA=[r for r in records if r['mask']==[True,True,False]])
    return {name:dict(fusion=score(rows),visual=score(rows,'visual_prediction'),
        gate_mean=sum(r['gate'] for r in rows)/len(rows) if rows else None,
        gate_min=min((r['gate'] for r in rows),default=None),
        gate_max=max((r['gate'] for r in rows),default=None),
        gained=sum(r['prediction']==r['target'] and r['visual_prediction']!=r['target'] for r in rows),
        lost=sum(r['prediction']!=r['target'] and r['visual_prediction']==r['target'] for r in rows),
        by_class={str(c):dict(n=sum(r['target']==c for r in rows),
            gate_mean=(sum(r['gate'] for r in rows if r['target']==c)/sum(r['target']==c for r in rows)) if any(r['target']==c for r in rows) else None,
            gained=sum(r['target']==c and r['prediction']==c and r['visual_prediction']!=c for r in rows),
            lost=sum(r['target']==c and r['prediction']!=c and r['visual_prediction']==c for r in rows)) for c in range(4)})
        for name,rows in subsets.items()}


@torch.inference_mode()
def evaluate(model, rows, batch, size):
    model.eval()
    records, loss = [], 0.
    for start in range(0,len(rows),size):
        selected=rows[start:start+size]
        data=batch(selected)
        out=model(data)
        if not all(torch.isfinite(v).all() for v in out.values()):
            raise FloatingPointError('Nonfinite validation output')
        loss += F.cross_entropy(out['logits'],data['labels'],reduction='sum').item()
        mask=torch.stack([torch.ones_like(data['audio_mask']),data['audio_mask'],data['text_mask']],1)
        absent=~mask[:,1:].any(1)
        if not torch.equal(out['logits'][absent],out['visual_logits'][absent]):
            raise ValueError('Visual logits changed without context')
        for row,y,p,v,g,m in zip(selected,data['labels'].tolist(),out['logits'].argmax(1).tolist(),
                out['visual_logits'].argmax(1).tolist(),out['gate'].tolist(),mask.tolist()):
            records.append(dict(sample_id=row['sample_id'],target=y,prediction=p,visual_prediction=v,
                                gate=g,mask=m,modality_state=row['modality_state']))
    return records,loss/len(rows)


def best_epoch(history):
    return max(range(len(history)),key=lambda i:(history[i]['metrics']['overall']['fusion']['macro_f1'],
        history[i]['metrics']['overall']['fusion']['balanced_accuracy']))+1


def completed(folder, signature):
    if not (folder/'validation.json').exists():
        return False
    report=pilot.read_json(folder/'validation.json')
    checksum=report.pop('summary_sha256',None)
    if checksum!=pilot.json_digest(report) or report['signature']!=signature or report['status']!='complete':
        raise ValueError('Completed signature changed')
    if set(report['artifact_sha256'])!=set(ARTIFACTS):
        raise ValueError('Artifact inventory differs')
    for name,sha in report['artifact_sha256'].items():
        if pilot.sha256(folder/name)!=sha:
            raise ValueError('Completed artifact changed: '+name)
    return True


def fit(folder,signature,model,train,val,batch):
    cfg=signature['config']
    initial=pilot.model_digest(model)
    model.to(signature['device'])
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                               lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    state=dict(signature=signature,initial_sha256=initial,epoch=0,history=[],predictions_by_epoch=[],
               best_epoch=None,best_model=None,bad_epochs=0,optimizer_updates=0)
    if (folder/'resume.pt').exists():
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        if state['signature']!=signature or state['initial_sha256']!=initial:
            raise ValueError('Resume configuration or initialization changed')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng_cpu'])
        if signature['device']=='cuda':torch.cuda.set_rng_state_all(state['rng_cuda'])
        print('Resume epoch',state['epoch'],flush=True)
    while state['epoch']<cfg['max_epochs'] and state['bad_epochs']<cfg['patience']:
        epoch=state['epoch'];order=np.random.default_rng(cfg['seed']+epoch).permutation(len(train))
        ordered=[train[i] for i in order];steps=[];model.train()
        for start in range(0,len(train),cfg['batch_size']):
            selected=ordered[start:start+cfg['batch_size']];data=batch(selected)
            optimizer.zero_grad(set_to_none=True)
            out=model(data);loss=F.cross_entropy(out['logits'],data['labels'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            updated=bool((data['audio_mask']|data['text_mask']).any())
            norm=0.
            if updated:
                loss.backward()
                norms=[p.grad.detach().norm().item() for p in model.parameters() if p.grad is not None]
                norm=math.hypot(*norms)
                if not math.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
                if any(p.grad is not None for p in model.reference.parameters()):raise ValueError('Reference received gradient')
                optimizer.step();state['optimizer_updates']+=1
            steps.append(dict(batch_size=len(selected),loss=loss.item(),gradient_l2=norm,updated=updated,
                context_rows=int((data['audio_mask']|data['text_mask']).sum()),
                audio_rows=int(data['audio_mask'].sum()),text_rows=int(data['text_mask'].sum())))
        pred,val_loss=evaluate(model,val,batch,cfg['batch_size']);diag=metrics(pred)
        state['history'].append(dict(epoch=epoch+1,order_sha256=pilot.json_digest([r['sample_id'] for r in ordered]),
            steps=steps,train_loss=sum(x['loss']*x['batch_size'] for x in steps)/len(train),
            validation_loss=val_loss,optimizer_updates=state['optimizer_updates'],metrics=diag))
        state['predictions_by_epoch'].append(pred)
        best=best_epoch(state['history'])
        if best==epoch+1:
            state['best_model']={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            state['bad_epochs']=0
        else:state['bad_epochs']+=1
        state.update(epoch=epoch+1,best_epoch=best,model=model.state_dict(),optimizer=optimizer.state_dict(),
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all() if signature['device']=='cuda' else [])
        save_checkpoint(folder/'resume.pt',state)
        save_json_atomic(folder/'history.json',state['history'])
        print(signature['mode'],'epoch',epoch+1,'F1',diag['overall']['fusion']['macro_f1'],'best',best,flush=True)
    for name,value in [('history.json',state['history']),('predictions_by_epoch.json',state['predictions_by_epoch']),
                       ('validation_predictions.json',state['predictions_by_epoch'][state['best_epoch']-1])]:
        save_json_atomic(folder/name,value)
    save_checkpoint(folder/'best.pt',dict(signature=signature,epoch=state['best_epoch'],model=state['best_model']))
    report=dict(status='complete',signature=signature,initial_sha256=initial,epochs=state['epoch'],
        best_epoch=state['best_epoch'],optimizer_updates=state['optimizer_updates'],
        metrics=state['history'][state['best_epoch']-1]['metrics'],
        artifact_sha256={n:pilot.sha256(folder/n) for n in ARTIFACTS})
    report['summary_sha256']=pilot.json_digest(report)
    save_json_atomic(folder/'validation.json',report)
    return report


def run(args):
    pilot.SEED=args.seed
    environment=pilot.configure(torch.device(args.device))
    cache,ac6,scaler,train,val,sources=pilot.load_inputs()
    cfg=pilot.read_json(ROOT/'configs/cmose_context_gate03_v1.json');cfg=dict(cfg,seed=args.seed)
    # Seed immediately before construction so full/half/learned share every initial tensor.
    torch.manual_seed(args.seed)
    reference,refmeta=load_reference(args.seed,args.smoke)
    model=ContextGate(reference,args.mode)
    if args.smoke:
        train,val=pilot.smoke_rows(train,1),pilot.smoke_rows(val,2)
        cfg.update(batch_size=4,max_epochs=2)
    sources.update({n:pilot.sha256(ROOT/n) for n in CODE})
    sources.update({n:pilot.sha256(ROOT/n) for n in ('configs/cmose_context_gate03_v1.json','context_gate_inputs/references.json')})
    signature=dict(version=VERSION,config=cfg,seed=args.seed,mode=args.mode,device=args.device,smoke=args.smoke,
                   environment=environment,sources=sources,reference=refmeta)
    folder=args.output/args.mode;folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'.run.lock'),timeout=0):
        if (folder/'run.json').exists() and pilot.read_json(folder/'run.json')!=signature:
            raise ValueError('Existing run differs; select new STORE')
        if completed(folder,signature):
            print('Verified completed',args.mode,flush=True);return
        save_json_atomic(folder/'run.json',signature)
        def batch(rows):
            data=pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
            for name in ('audio_mask','text_mask'):
                if data[name].tolist()!=[r[name]=='True' for r in rows]:raise ValueError('Mask differs')
            return {k:v.to(args.device) for k,v in data.items()}
        fit(folder,signature,model,train,val,batch)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(42,43,44),required=True)
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.device=='cpu' and not args.smoke:p.error('Full runs use Colab GPU')
    run(args)
