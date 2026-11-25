"""Complete-epoch EMOE development runs, with atomic recovery at epoch boundaries."""
from functools import partial
from cmose_emoe_weighted import class_weights, weighted_emoe_loss
import argparse
import importlib
import io
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from cmose_emoe import CMOSEEMOE
from cmose_training_io import atomic_bytes, save_json_atomic
from emoe_pilot_diagnostics import summarize_predictions

pilot = importlib.import_module('27_train_cmose_emoe_pilot')
ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs/cmose_emoe_weighted_v1.json'
MODES = ('uniform', 'routed')
ARTIFACTS = ('run.json', 'history.json', 'predictions_by_epoch.json', 'validation_predictions.json',
             'best.pt', 'resume.pt')
EXTRA_SOURCES = ('30_train_cmose_emoe_weighted.py', 'cmose_training_io.py',
                 'configs/cmose_emoe_weighted_v1.json', 'tools/summarize_emoe_weighted.py',
                 'tools/summarize_emoe_pilot.py', 'cmose_emoe_weighted.py')


def checkpoint(path, state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    atomic_bytes(path, buffer.getvalue())


def selected_epoch(history):
    """Lexicographic validation score, preserving the first exact tie."""
    return max(range(len(history)), key=lambda i: (
        history[i]['diagnostics']['overall']['macro_f1'],
        history[i]['diagnostics']['overall']['balanced_accuracy'])) + 1


def verified_complete(folder, signature):
    path = folder / 'validation.json'
    if not path.exists():
        return False
    report = pilot.read_json(path)
    checksum = report.pop('summary_sha256', None)
    if (checksum != pilot.json_digest(report) or report.get('signature') != signature
            or report.get('status') != 'complete' or set(report.get('artifact_sha256', {})) != set(ARTIFACTS)):
        raise ValueError('Completed run signature or summary changed')
    for name, sha in report['artifact_sha256'].items():
        if not (folder/name).is_file() or pilot.sha256(folder/name) != sha:
            raise ValueError(f'Completed artifact changed: {name}')
    return True


def fit(folder, signature, training, validation, batch):
    """One writer holds the outer FileLock. A recovery file is the authoritative state."""
    cfg = signature['config']
    device = torch.device(signature['device'])
    model = CMOSEEMOE()
    initial_sha = pilot.model_digest(model)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    state = dict(signature=signature, initial_state_sha256=initial_sha, epoch=0,
                 history=[], predictions_by_epoch=[], best_epoch=None, best_model=None, bad_epochs=0)
    resume = folder/'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['signature'] != signature or state['initial_state_sha256'] != initial_sha:
            raise ValueError('Recovery sources, environment or initialization differ')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['rng_cuda'])
        print(f"Resume {signature['mode']} from completed epoch {state['epoch']}", flush=True)
    while state['epoch'] < cfg['max_epochs'] and state['bad_epochs'] < cfg['patience']:
        epoch = state['epoch']
        indices = np.random.default_rng(cfg['seed'] + epoch).permutation(len(training))
        ordered = [training[i] for i in indices]
        steps = pilot.train_steps(model, optimizer, batch, ordered, cfg['batch_size'], signature['mode'])
        records, val_loss = pilot.evaluate(model, batch, validation, cfg['batch_size'], signature['mode'])
        diagnostics = summarize_predictions(records)
        means = {section: {key: sum(s[section][key] * s['batch_size'] for s in steps)/len(training)
                           for key in steps[0][section]} for section in ('raw', 'weighted')}
        state['history'].append(dict(epoch=epoch+1, updates=(epoch+1)*len(steps),
                                    order_sha256=pilot.json_digest([r['sample_id'] for r in ordered]),
                                    steps=steps, train_means=means, validation_loss=val_loss,
                                    diagnostics=diagnostics))
        state['predictions_by_epoch'].append(records)
        best = selected_epoch(state['history'])
        if best == epoch+1:
            state['best_model'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            state['bad_epochs'] = 0
        else:
            state['bad_epochs'] += 1
        state['best_epoch'] = best
        state['epoch'] = epoch+1
        state['model'] = model.state_dict()
        state['optimizer'] = optimizer.state_dict()
        state['rng_cpu'] = torch.get_rng_state()
        state['rng_cuda'] = torch.cuda.get_rng_state_all() if device.type == 'cuda' else []
        checkpoint(resume, state)
        # Regeneratable learning curves, available while Colab is still running.
        save_json_atomic(folder/'history.json', state['history'])
        overall = diagnostics['overall']
        counts = [r['predicted'] for r in overall['per_class']]
        print(f"{signature['mode']} epoch {epoch+1}: F1={overall['macro_f1']:.4f}, "
              f"predicted={counts}, best={best}, stale={state['bad_epochs']}", flush=True)
    best = state['best_epoch']
    save_json_atomic(folder/'history.json', state['history'])
    save_json_atomic(folder/'predictions_by_epoch.json', state['predictions_by_epoch'])
    save_json_atomic(folder/'validation_predictions.json', state['predictions_by_epoch'][best-1])
    checkpoint(folder/'best.pt', dict(model=state['best_model'], epoch=best, signature=signature))
    report = dict(status='complete', signature=signature, initial_state_sha256=initial_sha,
                  train_ids=[r['sample_id'] for r in training], validation_rows=len(validation),
                  epochs=state['epoch'], updates=state['history'][-1]['updates'], best_epoch=best,
                  diagnostics=state['history'][best-1]['diagnostics'],
                  validation_loss=state['history'][best-1]['validation_loss'],
                  artifact_sha256={n: pilot.sha256(folder/n) for n in ARTIFACTS})
    report['summary_sha256'] = pilot.json_digest(report)
    save_json_atomic(folder/'validation.json', report)
    return report


def run(args):
    pilot.SEED = args.seed
    environment = pilot.configure(torch.device(args.device))
    cache, ac6, scaler, training, validation, sources = pilot.load_inputs()
    cfg = dict(pilot.read_json(CONFIG), seed=args.seed)
    if cfg['seed'] not in (42, 43, 44) or cfg['modes'] != list(MODES):
        raise ValueError('This delivery uses seeds 42/43/44 and uniform/routed')
    counts = [sum(int(r['label_id']) == c for r in training) for c in range(4)]
    if counts != cfg['class_counts']:
        raise ValueError('Training class counts differ from declared weights')
    weights = class_weights(counts)
    if weights.tolist() != cfg['class_weight_values']:
        raise ValueError('Declared numeric weights differ from training counts')
    pilot.emoe_loss = partial(weighted_emoe_loss, class_weight=weights)
    if args.smoke:
        training, validation = pilot.smoke_rows(training, 1), pilot.smoke_rows(validation, 2)
        cfg = dict(cfg, max_epochs=2, batch_size=4)
    sources.update({n: pilot.sha256(ROOT/n) for n in EXTRA_SOURCES})
    signature = dict(version='cmose_emoe_weighted_v1', config=cfg, protocol=cfg['protocol'],
                     smoke=args.smoke, mode=args.mode, device=args.device,
                     sources=sources, environment=environment)
    folder = args.output/args.mode
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder/'.run.lock'), timeout=0):
        run_path = folder/'run.json'
        if run_path.exists() and pilot.read_json(run_path) != signature:
            raise ValueError('Existing run differs; use a new output directory')
        if verified_complete(folder, signature):
            print(f'Verified completed {args.mode}', flush=True)
            return
        save_json_atomic(run_path, signature)

        def batch(rows):
            data = pilot.inputs.cmose_batch(cache, ac6, rows, scaler)
            for key in ('audio_mask', 'text_mask'):
                if data[key].tolist() != [r[key] == 'True' for r in rows]:
                    raise ValueError('Frozen mask differs from cache')
            return {k: v.to(args.device) for k,v in data.items()}

        fit(folder, signature, training, validation, batch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=(42,43,44), required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.device == 'cpu' and not args.smoke:
        parser.error('Full experiments run on Colab GPU; CPU supports --smoke')
    run(args)
