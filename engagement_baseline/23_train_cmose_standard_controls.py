"""Input-group-disjoint evaluation, fresh model and train-only scalers."""
import argparse
import hashlib
import csv
import importlib.util
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from cmose_standard_controls import CONTROL_MODES, class_weights, epoch_indices, StagedFusion
from cmose_audio_text import AudioTextCache, sha256
from data_protocol import classification_metrics

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pilot_entry', ROOT/'19_train_cmose_colab.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
inputs = pilot.inputs


def atomic_json(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def capture_rng():
    return {'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def save_state(path, state, model, optimizer):
    state['model'] = model.state_dict()
    state['optimizer'] = optimizer.state_dict()
    state['rng'] = capture_rng()
    pilot.atomic_checkpoint(path, state)


def restore_rng(value, device):
    torch.set_rng_state(value['cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(value['cuda'])


def export_history(folder, history):
    atomic_json(folder/'history.json', history)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=['epoch','updates','train_loss','validation_loss',
        'macro_f1','balanced_accuracy','accuracy','ordinal_mae','best_epoch','bad_epochs'])
    writer.writeheader()
    for row in history:
        writer.writerow({key:row[key] for key in writer.fieldnames})
    temporary = folder/'history.csv.partial'
    temporary.write_text(stream.getvalue(), encoding='utf-8-sig')
    os.replace(temporary, folder/'history.csv')


def evaluate(model, rows, batch, batch_size):
    targets, predicted, records = [], [], []
    total_loss = 0.
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(rows), batch_size):
            selected = rows[offset:offset+batch_size]
            data = batch(selected)
            logits = model(data)
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite validation logits')
            total_loss += float(torch.nn.functional.cross_entropy(logits, data['labels'], reduction='sum').cpu())
            truth = data['labels'].cpu().tolist()
            pred = logits.argmax(1).cpu().tolist()
            targets.extend(truth)
            predicted.extend(pred)
            records.extend({'sample_id':row['sample_id'],'target':y,'prediction':p}
                           for row,y,p in zip(selected,truth,pred))
    return classification_metrics(targets,predicted), total_loss/len(rows), records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--control', choices=list(CONTROL_MODES), required=True)
    parser.add_argument('--visual-output', type=Path)
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seed', type=int, choices=[42,43,44], required=True)
    args = parser.parse_args()
    args.mode = CONTROL_MODES[args.control]
    if args.control == 'staged_ce' and args.visual_output is None:
        raise ValueError('Staged fusion requires same-seed visual output')
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime first')
    config_path = ROOT/'configs/cmose_group_multiseed_v1.json'
    config = json.loads(config_path.read_text())
    config['seed'] = args.seed
    config['control'] = args.control
    config['loss'] = 'class_weighted_cross_entropy' if args.control.endswith('_weighted') else 'unweighted_cross_entropy'
    config['sampling'] = 'inverse_frequency_replacement' if args.control.endswith('_sampler') else 'uniform_without_replacement'
    config['training_strategy'] = 'frozen_visual_backbone_and_classifier' if args.control=='staged_ce' else 'joint'
    if args.control=='staged_ce':
        config['initialization']='same_seed_visual_best_then_new_fusion_projections'
    manifest_path = inputs.PROTOCOL/(config['protocol']+'.csv')
    frozen = json.loads((inputs.PROTOCOL/'frozen.json').read_text())
    if sha256(manifest_path) != frozen['outputs'][manifest_path.name]:
        raise ValueError('Group protocol manifest changed')
    old = json.loads(inputs.CONFIG.read_text())
    device = torch.device(args.device)
    torch.set_num_threads(old['torch_threads'])
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device.type=='cuda':
        torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cudnn.benchmark=False
    reference_signature = None
    reference_state = None
    reference_provenance = None
    if args.control == 'staged_ce':
        reference_signature = json.loads((args.visual_output/'run.json').read_text())
        reference_result = json.loads((args.visual_output/'validation.json').read_text())
        if reference_signature['mode'] != 'visual' or reference_signature['seed'] != args.seed or reference_signature['protocol'] != config['protocol'] or reference_signature['smoke'] != args.smoke:
            raise ValueError('Reference seed/protocol/mode differs')
        if reference_result['signature'] != reference_signature or reference_result['status'] != 'complete':
            raise ValueError('Reference result differs')
        if reference_signature['config_sha256'] != sha256(config_path):
            raise ValueError('Reference training configuration differs')
        if reference_signature['source_sha256']['22_train_cmose_group_disjoint.py'] != sha256(ROOT/'22_train_cmose_group_disjoint.py') or reference_signature['protocol_manifest_sha256'] != sha256(manifest_path):
            raise ValueError('Reference source or split differs')
        reference_state = torch.load(args.visual_output/'best.pt',map_location='cpu',weights_only=True)
        if reference_state['signature'] != reference_signature or reference_state['epoch'] != reference_result['best_epoch']:
            raise ValueError('Reference checkpoint differs')
        reference_provenance = {'signature':reference_signature,'best_epoch':reference_state['epoch'],
                                'best_sha256':sha256(args.visual_output/'best.pt')}
    signature={'control':args.control,
        'controls_config_sha256':sha256(ROOT/'configs/cmose_standard_controls_v1.json'),
        'reference_provenance':reference_provenance,
        'seed':args.seed,
        'protocol':config['protocol'],
        'protocol_manifest_sha256':sha256(manifest_path),
        'parent_multiseed_trainer_sha256':sha256(ROOT/'21_train_cmose_multiseed.py'),
        'effective_config':config,
        'effective_config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
        'parent_trainer_sha256':sha256(ROOT/'20_train_cmose_multiepoch.py'),
        'mode':args.mode,'device':args.device,'smoke':args.smoke,
        'config_sha256':sha256(config_path),'pilot_config_sha256':sha256(inputs.CONFIG),
        'protocol_sha256':sha256(inputs.PROTOCOL/'frozen.json'),
        'source_sha256':{name:sha256(ROOT/name) for name in ['23_train_cmose_standard_controls.py','cmose_standard_controls.py',
            '19_train_cmose_colab.py','18_prepare_baseline_inputs.py','cmose_audio_text.py','cmose_visual.py','data_protocol.py']},
        'visual_cache_metadata_sha256':sha256(ROOT/'data/cmose_cache/visual_v1/metadata.json'),
        'audio_cache_metadata_sha256':sha256(ROOT/'data/cmose_cache/audio_text_v1/metadata.json'),
        'torch':str(torch.__version__),'numpy':np.__version__,
        'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None}
    folder=args.output
    folder.mkdir(parents=True,exist_ok=True)
    run_file=folder/'run.json'
    if run_file.exists():
        if json.loads(run_file.read_text())!=signature:
            raise ValueError('Run differs; select a new output directory')
    else:
        atomic_json(run_file,signature)
    if (folder/'validation.json').exists():
        final=json.loads((folder/'validation.json').read_text())
        if final['signature']!=signature:
            raise ValueError('Completed result signature mismatch')
        print('Completed run verified',folder,flush=True)
        return
    cache=AudioTextCache(ROOT/'data/cmose_cache/audio_text_v1',ROOT/'data/cmose_cache/visual_v1')
    raw_ac=np.load(cache.root/'ac6_released.npy',mmap_mode='r',allow_pickle=False)
    scaler=inputs.prepare_scalers(cache,raw_ac,config['protocol'])
    atomic_json(folder/'scaler.json',scaler)
    training=inputs.rows(config['protocol'],'train')
    validation=inputs.rows(config['protocol'],'validation')
    if args.smoke:
        training=[row for label in range(4) for row in [r for r in training if int(r['label_id'])==label][:2]]
        validation=[row for label in range(4) for row in [r for r in validation if int(r['label_id'])==label][:4]]
    batch_size=4 if args.smoke else config['batch_size']
    max_epochs=2 if args.smoke else config['max_epochs']
    def batch(selected):
        return {key:value.to(device) for key,value in inputs.cmose_batch(cache,raw_ac,selected,scaler).items()}
    labels=[int(row['label_id']) for row in training]
    weights=class_weights(labels)
    fit_information={'counts_0_1_2_3':np.bincount(labels,minlength=4).tolist(),
                     'class_weights_mean_one':weights.tolist(), 'train_indices':[int(row['cache_index']) for row in training]}
    atomic_json(folder/'control_fit.json',fit_information)
    if args.control=='staged_ce':
        reference=inputs.CMOSEPilot(old['cmose']['backbone'],'visual')
        reference.load_state_dict(reference_state['model'])
        model=StagedFusion(reference)
    else:
        model=inputs.CMOSEPilot(old['cmose']['backbone'],args.mode)
    model=model.to(device)
    loss_weights=torch.tensor(weights,dtype=torch.float32,device=device) if args.control.endswith('_weighted') else None
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    checkpoint=folder/'resume.pt'
    state={'signature':signature,'epoch':0,'next_batch':0,'updates':0,'loss_sum':0.,'seen':0,
           'history':[],'best_score':None,'best_epoch':None,'best_weights':None,'best_metrics':None,
           'best_predictions':None,'bad_epochs':0,'elapsed_seconds':0.}
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['signature']!=signature:
            raise ValueError('Recovery checkpoint differs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'],device)
        print('Resume epoch/batch',state['epoch']+1,state['next_batch'],flush=True)
    export_history(folder,state['history'])
    while state['epoch']<max_epochs and state['bad_epochs']<config['patience']:
        started=time.monotonic()
        epoch=state['epoch']
        order=epoch_indices(labels,config['seed'],epoch,args.control.endswith('_sampler'))
        batches=(len(training)+batch_size-1)//batch_size
        model.train()
        for step in range(state['next_batch'],batches):
            selected=[training[i] for i in order[step*batch_size:(step+1)*batch_size]]
            data=batch(selected)
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(data),data['labels'],weight=loss_weights)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite gradient')
            optimizer.step()
            state['updates']+=1
            state['next_batch']=step+1
            state['seen']+=len(selected)
            state['loss_sum']+=float(loss.detach().cpu())*len(selected)
            if args.smoke or (step+1)%config['checkpoint_every_updates']==0 or step+1==batches:
                if device.type=='cuda':torch.cuda.synchronize()
                state['elapsed_seconds']+=time.monotonic()-started
                save_state(checkpoint,state,model,optimizer)
                started=time.monotonic()
        metrics,val_loss,predictions=evaluate(model,validation,batch,batch_size)
        score=(metrics['macro_f1'],metrics['balanced_accuracy'])
        if state['best_score'] is None or score>tuple(state['best_score']):
            state['best_score']=score
            state['best_epoch']=epoch+1
            state['best_weights']={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            state['best_metrics']=metrics
            state['best_predictions']=predictions
            state['bad_epochs']=0
        else:
            state['bad_epochs']+=1
        row={'epoch':epoch+1,'updates':state['updates'],'train_loss':state['loss_sum']/state['seen'],
             'validation_loss':val_loss,**{k:metrics[k] for k in ['macro_f1','balanced_accuracy','accuracy','ordinal_mae']},
             'best_epoch':state['best_epoch'],'bad_epochs':state['bad_epochs']}
        state['history'].append(row)
        state['epoch']=epoch+1
        state['next_batch']=0
        state['seen']=0
        state['loss_sum']=0.
        state['elapsed_seconds']+=time.monotonic()-started
        save_state(checkpoint,state,model,optimizer)
        export_history(folder,state['history'])
        print(json.dumps(row),flush=True)
    # Recovery state is authoritative; derivatives can be recreated after interruption.
    export_history(folder,state['history'])
    pilot.atomic_checkpoint(folder/'best.pt',{'model':state['best_weights'],'epoch':state['best_epoch'],'signature':signature})
    atomic_json(folder/'validation_predictions.json',state['best_predictions'])
    final={'status':'complete','signature':signature,'epochs':state['epoch'],'updates':state['updates'],
           'best_epoch':state['best_epoch'],'validation':state['best_metrics'],
           'elapsed_seconds':state['elapsed_seconds'],'train_rows':len(training),'validation_rows':len(validation),
           'stage':'smoke' if args.smoke else 'standard_controls_group_validation'}
    atomic_json(folder/'validation.json',final)
    print(json.dumps(final),flush=True)


if __name__=='__main__':main()
