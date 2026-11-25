"""Portable CMOSE train/validation pilot with step-level recovery."""
import argparse
import importlib.util
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from cmose_audio_text import AudioTextCache, sha256
from data_protocol import classification_metrics

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('inputs', ROOT/'18_prepare_baseline_inputs.py')
inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inputs)


def atomic_checkpoint(path, state):
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as stream:
        torch.save(state, stream)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', choices=['cmose_main', 'cmose_group_disjoint'], default='cmose_main')
    parser.add_argument('--mode', choices=['visual','visual_ac6','visual_bert','visual_ac6_bert'], default='visual')
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    parser.add_argument('--smoke-steps', type=int, default=0)
    args = parser.parse_args()
    if args.smoke_steps < 0 or args.smoke_steps > 128:
        raise ValueError('Smoke budget must be between 1 and 128; 0 selects pilot budget')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Select a GPU runtime first.')
    config = json.loads(inputs.CONFIG.read_text())
    torch.set_num_threads(config['torch_threads'])
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    signature = {'protocol': args.protocol, 'mode': args.mode, 'device': args.device,
                 'steps': args.smoke_steps or config['updates_per_model_cap'],
                 'config_sha256': sha256(inputs.CONFIG),
                 'protocol_sha256': sha256(inputs.PROTOCOL/'frozen.json'),
                 'trainer_sha256': sha256(__file__), 'inputs_sha256': sha256(inputs.__file__),
                 'backbone_sha256': sha256(ROOT/'cmose_visual.py')}
    run_file = args.output/'run.json'
    if run_file.exists():
        if json.loads(run_file.read_text()) != signature:
            raise ValueError('Output belongs to a different run. Select a new output directory.')
    else:
        run_file.write_text(json.dumps(signature, indent=2), encoding='utf-8')
    result_file = args.output/'validation.json'
    if result_file.exists():
        print('Completed run exists:', result_file)
        return
    cache = AudioTextCache(ROOT/'data/cmose_cache/audio_text_v1', ROOT/'data/cmose_cache/visual_v1')
    raw_ac = np.load(cache.root/'ac6_released.npy', mmap_mode='r', allow_pickle=False)
    scaler = inputs.prepare_scalers(cache, raw_ac, args.protocol)
    (args.output/'scaler.json').write_text(json.dumps(scaler), encoding='utf-8')
    training = inputs.rows(args.protocol, 'train')
    validation = inputs.rows(args.protocol, 'validation')
    order = np.random.default_rng(config['seed']).permutation(len(training))
    batch_size = config['cmose']['batch_size']
    total_steps = min(signature['steps'], (len(order)+batch_size-1)//batch_size)
    model = inputs.CMOSEPilot(config['cmose']['backbone'], args.mode).to(device)
    opt = config['optimizer']
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt['lr'], weight_decay=opt['weight_decay'],
                                 betas=tuple(opt['betas']), eps=opt['eps'])
    checkpoint = args.output/'resume.pt'
    start_step, losses, elapsed = 0, [], 0.
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if state['signature'] != signature:
            raise ValueError('Checkpoint signature differs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start_step, losses, elapsed = state['step'], state['losses'], state['elapsed_seconds']
        print('Resuming after update', start_step, flush=True)
    started = time.monotonic()
    def batch(selected):
        return {key: value.to(device) for key,value in inputs.cmose_batch(cache, raw_ac, selected, scaler).items()}
    model.train()
    for step in range(start_step, total_steps):
        selected = [training[index] for index in order[step*batch_size:(step+1)*batch_size]]
        data = batch(selected)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(data), data['labels'])
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('Nonfinite gradient')
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if device.type == 'cuda':
            torch.cuda.synchronize()
        atomic_checkpoint(checkpoint, {'signature': signature, 'step':step+1, 'model':model.state_dict(),
                          'optimizer':optimizer.state_dict(), 'torch_rng':torch.get_rng_state(),
                          'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                          'losses':losses, 'elapsed_seconds':elapsed+time.monotonic()-started})
        if (step+1)%16 == 0 or step+1 == total_steps:
            print(f'Update {step+1}/{total_steps}, loss={losses[-1]:.5f}', flush=True)
    targets, predictions, prediction_rows = [], [], []
    model.eval()
    with torch.no_grad():
        for offset in range(0,len(validation),batch_size):
            selected = validation[offset:offset+batch_size]
            data = batch(selected)
            logits = model(data)
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite validation outputs')
            pred = logits.argmax(1).cpu().tolist()
            truth = data['labels'].cpu().tolist()
            targets.extend(truth)
            predictions.extend(pred)
            prediction_rows.extend({'sample_id':row['sample_id'],'target':y,'prediction':p}
                                   for row,y,p in zip(selected,truth,pred))
    (args.output/'validation_predictions.json').write_text(json.dumps(prediction_rows),encoding='utf-8')
    result = {'status':'complete', 'signature':signature,'updates':total_steps,'last_training_loss':losses[-1],
              'elapsed_seconds':elapsed+time.monotonic()-started,'validation':classification_metrics(targets,predictions),
              'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None,
              'stage':'smoke' if args.smoke_steps else 'one_epoch_capped_pilot'}
    temporary = result_file.with_suffix('.partial')
    temporary.write_text(json.dumps(result,indent=2),encoding='utf-8')
    os.replace(temporary,result_file)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
