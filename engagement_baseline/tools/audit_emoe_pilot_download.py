"""Verify a returned Colab pilot and replay eight frozen validation rows per mode on CPU."""
import argparse
import hashlib
import importlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.summarize_emoe_pilot import ARTIFACTS, MODES, read_protocol, summarize
from cmose_emoe import CMOSEEMOE
from cmose_training_io import save_json_atomic

runner = importlib.import_module('27_train_cmose_emoe_pilot')


def check_archive(source, folder):
    members = {f'{mode}/{name}' for mode in MODES for name in (*ARTIFACTS, 'validation.json')}
    members.add('comparison.json')
    archive_sha = runner.sha256(source)
    with zipfile.ZipFile(source) as z:
        if len(z.namelist()) != len(members) or set(z.namelist()) != members or z.testzip() is not None:
            raise ValueError('Archive inventory or CRC differs from the pilot format')
        z.extractall(folder)
        original = json.loads(z.read('comparison.json'))
    if summarize(folder) != original:
        raise ValueError('Recomputed comparison differs from Colab comparison')
    return archive_sha, len(members)


@torch.inference_mode()
def check_models(folder):
    cache, ac6, scaler, _, _, sources = runner.load_inputs()
    _, train, validation = read_protocol(False)
    selected = runner.smoke_rows(validation, 1)
    x = runner.inputs.cmose_batch(cache, ac6, selected, scaler)
    x.pop('labels')
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = CMOSEEMOE().eval()
    initial_hash = runner.model_digest(model)
    checks = {}
    for mode in MODES:
        path = folder / mode
        report = runner.read_json(path/'validation.json')
        if report['signature']['sources'] != sources:
            raise ValueError(f'{mode}: code/data sources differ from local files')
        history = runner.read_json(path/'history.json')
        for j, step in enumerate(history):
            chunk = train[j*32:(j+1)*32]
            expected = [len(chunk)] + [sum(r[k] == 'True' for r in chunk) for k in ('audio_mask','text_mask')]
            if step['expert_support'] != expected:
                raise ValueError(f'{mode}: wrong expert support at update {j+1}')
        pred = runner.read_json(path/'validation_predictions.json')
        truth = [r['target'] for r in pred]
        fused = [r['prediction'] for r in pred]
        metrics = report['diagnostics']['overall']
        macro = f1_score(truth, fused, labels=[0,1,2,3], average='macro', zero_division=0)
        if abs(macro - metrics['macro_f1']) > 1e-12 or confusion_matrix(
                truth, fused, labels=[0,1,2,3]).tolist() != metrics['confusion_matrix_true_rows']:
            raise ValueError(f'{mode}: independent sklearn metrics differ')
        state = torch.load(path/'final.pt', map_location='cpu', weights_only=True)
        if state['signature'] != report['signature'] or state['updates'] != 32:
            raise ValueError(f'{mode}: checkpoint signature/budget differs')
        model.load_state_dict(state['model'], strict=True)
        out = model(x, uniform=mode == 'uniform')
        by_id = {r['sample_id']: r for r in pred}
        subset = [by_id[r['sample_id']] for r in selected]
        if out['logits'].argmax(1).tolist() != [r['prediction'] for r in subset]:
            raise ValueError(f'{mode}: replayed fused classes differ')
        for r, logits in zip(subset, out['expert_logits']):
            if any(valid and logits[i].argmax().item() != r['expert_predictions'][i]
                   for i,valid in enumerate(r['mask'])):
                raise ValueError(f'{mode}: replayed expert classes differ')
        max_delta = float(np.max(np.abs(out['weights'].numpy() - np.array([r['weights'] for r in subset]))))
        if not max_delta <= 1e-5:
            raise ValueError(f'{mode}: replayed routing differs by {max_delta}')
        checks[mode] = {'replayed_rows': len(subset), 'max_abs_weight_difference': max_delta,
                        'local_seed42_init_matches_export': initial_hash == report['initial_state_sha256']}
    return {'mode_checks': checks, 'sample_ids': [r['sample_id'] for r in selected],
            'local_initial_sha256': initial_hash, 'local_torch': str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    dest = ROOT/'results/colab_emoe_pilot_comparison_v1'
    dest.mkdir(parents=True, exist_ok=True)
    original = dest/'cmose_emoe_pilot_comparison_v1.zip'
    if original.exists() and runner.sha256(original) != runner.sha256(args.archive):
        raise ValueError('A different pilot was already archived at this destination')
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        folder = Path(temp)
        sha, count = check_archive(args.archive, folder)
        replay = check_models(folder)
        if not original.exists():
            temporary_copy = folder/'verified.zip'
            shutil.copyfile(args.archive, temporary_copy)
            if runner.sha256(temporary_copy) != sha:
                raise ValueError('Source ZIP changed during audit')
            temporary_copy.replace(original)
        (folder/'comparison.json').replace(dest/'comparison.json')
        result = {'status': 'passed', 'archive_sha256': sha, 'members_crc_checked': count,
                  'comparison_matches_colab': True, 'full_validation_sklearn_check': True,
                  'source_and_history_expert_support_checked': True, **replay}
        save_json_atomic(dest/'verification.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
