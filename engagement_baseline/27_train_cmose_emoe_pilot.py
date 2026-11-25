"""Train one fixed-budget EMOE mode and evaluate its terminal weights on validation.

An interrupted mode restarts from seed 42 (at most 32 updates). A completed
mode is skipped only after rechecking its signature and each output digest.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from torch.nn import functional as F

from cmose_audio_text import AudioTextCache, sha256
from cmose_emoe import CMOSEEMOE, emoe_loss

inputs = importlib.import_module('18_prepare_baseline_inputs')
ROOT = Path(__file__).resolve().parent
PROTOCOL = 'cmose_group_disjoint'
SEED = 42
MODES = ('uniform', 'routed', 'balance', 'distill', 'full')
ARTIFACTS = ('run.json', 'history.json', 'final.pt', 'validation_predictions.json')
CODE = ('27_train_cmose_emoe_pilot.py', 'cmose_emoe.py', 'emoe_pilot_diagnostics.py',
        '18_prepare_baseline_inputs.py', 'cmose_audio_text.py', 'cmose_visual.py',
        'data_protocol.py')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def json_digest(value):
    canonical = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                           allow_nan=False).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()


def save_json(path, value):
    partial = path.with_suffix(path.suffix + '.partial')
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                       encoding='utf-8')
    partial.replace(path)


def completed(folder, signature):
    marker = folder / 'validation.json'
    if not marker.exists():
        return False
    report = read_json(marker)
    digest = report.pop('summary_sha256', None)
    if digest != json_digest(report) or report.get('signature') != signature or report.get('status') != 'complete':
        raise ValueError(f'Invalid completed summary or incompatible run in {folder}')
    hashes = report.get('artifact_sha256', {})
    if set(hashes) != set(ARTIFACTS):
        raise ValueError(f'Incomplete artifact inventory in {folder}')
    for name in ARTIFACTS:
        path = folder / name
        if not path.is_file() or sha256(path) != hashes[name]:
            raise ValueError(f'Completed artifact is missing or changed: {path}')
    return True


def smoke_rows(rows, per_cell):
    chosen = []
    for label in range(4):
        for flag in ('False', 'True'):
            matches = [r for r in rows if int(r['label_id']) == label
                       and r['audio_mask'] == r['text_mask'] == flag]
            if len(matches) < per_cell:
                raise ValueError(f'Insufficient smoke coverage for label={label}, A/T={flag}')
            chosen.extend(matches[:per_cell])
    return chosen


def select_rows(train, validation, smoke):
    if len(train) != 8180 or len(validation) != 1870:
        raise ValueError('Expected 8,180 train and 1,870 validation rows')
    if smoke:
        return smoke_rows(train, 1), smoke_rows(validation, 2), 4
    order = np.random.default_rng(SEED).permutation(len(train))[:1024]
    return [train[i] for i in order], validation, 32


def load_inputs():
    frozen_path = inputs.PROTOCOL / 'frozen.json'
    manifest = inputs.PROTOCOL / (PROTOCOL + '.csv')
    scaler_path = inputs.OUTPUT / (PROTOCOL + '_scaler.json')
    baseline_path = inputs.OUTPUT / 'cmose_report.json'
    source_paths = [ROOT / name for name in CODE] + [frozen_path, manifest, scaler_path, baseline_path]
    cache_dir = ROOT / 'data/cmose_cache'
    audio_dir, visual_dir = cache_dir / 'audio_text_v1', cache_dir / 'visual_v1'
    source_paths.extend([audio_dir/'metadata.json', visual_dir/'metadata.json'])
    sources = {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_paths}
    frozen = read_json(frozen_path)
    baseline = read_json(baseline_path)
    if (sources[frozen_path.relative_to(ROOT).as_posix()] != baseline['protocol_sha256']
            or sources[manifest.relative_to(ROOT).as_posix()] != frozen['outputs'][manifest.name]
            or sources[scaler_path.relative_to(ROOT).as_posix()] != baseline[PROTOCOL]['scaler_sha256']):
        raise ValueError('Frozen protocol or group scaler fingerprint changed')
    train = inputs.rows(PROTOCOL, 'train')
    validation = inputs.rows(PROTOCOL, 'validation')
    scaler = read_json(scaler_path)
    if scaler['train_indices'] != [int(r['cache_index']) for r in train] or scaler['audio_fit_count'] != 1934:
        raise ValueError('Scaler was not fitted on the frozen group training population')
    # AudioTextCache checks the complete audio/text payload against its metadata.
    cache = AudioTextCache(audio_dir, visual_dir)
    visual_files = read_json(visual_dir/'metadata.json')['files']
    for name in ('manifest.csv', 'chunks.npy', 'chunk_valid_counts.npy', 'i3d.npy', 'labels.npy'):
        if sha256(visual_dir / name) != visual_files[name]['sha256']:
            raise ValueError(f'Visual input differs from metadata: {name}')
    ac6 = np.load(audio_dir / 'ac6_released.npy', mmap_mode='r', allow_pickle=False)
    return cache, ac6, scaler, train, validation, sources


def model_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, array.dtype.str, array.shape]).encode('utf-8') + b'\0')
        h.update(array.tobytes())
    return h.hexdigest()


def gradient_norms(model):
    groups = {key: [] for key in ('router', 'visual', 'audio', 'text', 'expert_heads', 'fused_head')}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            key = 'router' if name.startswith('router_') else name.split('.')[0]
            groups[key].append(torch.linalg.vector_norm(parameter.grad.detach()))
    values = {key: float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.
              for key, norms in groups.items()}
    values['all'] = math.hypot(*values.values())
    if not math.isfinite(values['all']):
        raise FloatingPointError('Nonfinite gradient norm')
    return values


def train_steps(model, optimizer, batch, rows, batch_size, mode):
    model.train()
    history = []
    balance, distill = mode in ('balance', 'full'), mode in ('distill', 'full')
    for start in range(0, len(rows), batch_size):
        data = batch(rows[start:start + batch_size])
        labels = data.pop('labels')
        optimizer.zero_grad(set_to_none=True)
        out = model(data, uniform=mode == 'uniform')
        terms = emoe_loss(out, labels, balance=balance, distill=distill)
        raw = {k: v.detach().item() for k, v in terms.items()}
        if not all(math.isfinite(v) for v in raw.values()):
            raise FloatingPointError('Nonfinite training loss')
        weighted = {'fused_ce': raw['fused_ce'], 'expert_ce': raw['expert_ce'],
                    'entropy': .1 * raw['entropy'] if balance else 0.,
                    'similarity': .01 * raw['similarity'] if balance else 0.,
                    'distill': .1 * raw['distill'] if distill else 0.}
        if not math.isclose(sum(weighted.values()), raw['total'], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError('Loss component accounting mismatch')
        terms['total'].backward()
        norms = gradient_norms(model)
        optimizer.step()
        history.append({'update': len(history) + 1, 'batch_size': len(labels), 'raw': raw,
                        'weighted': weighted, 'gradient_l2': norms,
                        'expert_support': out['mask'].sum(0).cpu().tolist()})
    return history


@torch.inference_mode()
def evaluate(model, batch, rows, batch_size, mode):
    model.eval()
    records, loss_sum = [], 0.
    for start in range(0, len(rows), batch_size):
        selected = rows[start:start + batch_size]
        data = batch(selected)
        labels = data.pop('labels')
        out = model(data, uniform=mode == 'uniform')
        if not all(torch.isfinite(out[key]).all() for key in ('logits', 'weights', 'expert_logits')):
            raise FloatingPointError('Nonfinite validation output')
        loss_sum += F.cross_entropy(out['logits'], labels, reduction='sum').item()
        predictions = out['logits'].argmax(1).tolist()
        experts = out['expert_logits'].argmax(-1).tolist()
        for row, truth, pred, mask, weights, choices in zip(
                selected, labels.tolist(), predictions, out['mask'].tolist(), out['weights'].tolist(), experts):
            records.append({'sample_id': row['sample_id'], 'target': truth, 'prediction': pred,
                            'modality_state': row['modality_state'], 'mask': mask, 'weights': weights,
                            'expert_predictions': [c if valid else None for c, valid in zip(choices, mask)]})
    return records, loss_sum / len(rows)


def configure(device):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Select a CUDA runtime before running the GPU pilot')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {'python': platform.python_version(), 'platform': platform.system(),
            'machine': platform.machine(), 'torch': str(torch.__version__), 'numpy': np.__version__,
            'pandas': pd.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None,
            'threads': torch.get_num_threads(), 'deterministic': True, 'tf32': False,
            'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG']}


def run(args, folder):
    from emoe_pilot_diagnostics import summarize_predictions

    device = torch.device(args.device)
    environment = configure(device)
    cache, ac6, scaler, train, val, sources = load_inputs()
    rows, validation, batch_size = select_rows(train, val, args.smoke)
    signature = {'version': 'cmose_emoe_pilot_v1', 'protocol': PROTOCOL, 'mode': args.mode,
                 'seed': SEED, 'smoke': args.smoke, 'device': args.device,
                 'batch_size': batch_size, 'updates': len(rows) // batch_size,
                 'optimizer': 'AdamW', 'learning_rate': .001, 'weight_decay': .001,
                 'checkpoint': 'terminal', 'sources': sources, 'environment': environment}
    run_path = folder / 'run.json'
    if run_path.exists() and read_json(run_path) != signature:
        raise ValueError(f'Existing run has different inputs or settings; select a new output path: {folder}')
    if completed(folder, signature):
        print(f'Verified completed mode {args.mode}: {folder}', flush=True)
        return
    save_json(run_path, signature)

    def batch(selected):
        data = inputs.cmose_batch(cache, ac6, selected, scaler)
        for key in ('audio_mask', 'text_mask'):
            if data[key].tolist() != [row[key] == 'True' for row in selected]:
                raise ValueError(f'Cache/manifest {key} mismatch')
        return {key: value.to(device) for key, value in data.items()}

    model = CMOSEEMOE()
    initial_digest = model_digest(model)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=signature['learning_rate'],
                                  weight_decay=signature['weight_decay'])
    history = train_steps(model, optimizer, batch, rows, batch_size, args.mode)
    records, validation_loss = evaluate(model, batch, validation, batch_size, args.mode)
    diagnostics = summarize_predictions(records)
    save_json(folder/'history.json', history)
    save_json(folder/'validation_predictions.json', records)
    partial = folder / 'final.pt.partial'
    torch.save({'signature': signature, 'updates': len(history),
                'model': {k: v.detach().cpu() for k, v in model.state_dict().items()}}, partial)
    partial.replace(folder / 'final.pt')
    final = {'status': 'complete', 'signature': signature, 'updates': len(history),
             'initial_state_sha256': initial_digest, 'train_ids': [r['sample_id'] for r in rows],
             'validation_rows': len(records), 'validation_loss': validation_loss,
             'diagnostics': diagnostics, 'artifact_sha256': {n: sha256(folder/n) for n in ARTIFACTS}}
    final['summary_sha256'] = json_digest(final)
    save_json(folder / 'validation.json', final)
    print(f'Completed {args.mode}: {len(history)} updates, {len(records)} validation rows. {folder}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Common parent of per-mode directories')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--smoke', action='store_true', help='Two updates and 16 validation samples')
    parser.add_argument('--mode', choices=MODES, required=True)
    args = parser.parse_args()
    if args.device == 'cpu' and not args.smoke:
        parser.error('The 32-update pilot requires CUDA. Use --smoke for the bounded CPU check.')
    folder = args.output / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / '.run.lock'), timeout=0):
        run(args, folder)


if __name__ == '__main__':
    main()
