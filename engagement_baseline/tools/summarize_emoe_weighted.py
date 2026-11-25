"""Verify all epochs and best checkpoints, then export four matched EMOE runs."""
import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cmose_training_io import save_json_atomic
from data_protocol import classification_metrics
from tools.summarize_emoe_pilot import (
    require, verify_predictions, verify_history, paired_comparison, export_archive)

trainer = importlib.import_module('30_train_cmose_emoe_weighted')
pilot = trainer.pilot
SEED = 42
REFERENCE = ROOT/f'results/colab_group_disjoint_comparison_v1/{SEED}/visual'


def verify_mode(output, mode, smoke, train, val):
    folder = output/mode
    sig = pilot.read_json(folder/'run.json')
    cfg = dict(pilot.read_json(trainer.CONFIG), seed=SEED)
    require(trainer.class_weights(cfg['class_counts']).tolist() == cfg['class_weight_values'],
            'Numeric class weights differ from declared counts')
    if smoke:
        cfg.update(max_epochs=2, batch_size=4)
    require(sig['config'] == cfg and sig['mode'] == mode and sig['smoke'] is smoke
            and sig['version'] == cfg['version'] and sig['protocol'] == 'cmose_group_disjoint',
            f'{mode}: signature differs from declared experiment')
    require(smoke or sig['device'] == 'cuda', 'Full training requires GPU')
    expected_sources = set(pilot.CODE) | set(trainer.EXTRA_SOURCES) | {
        'data/protocols/data_evaluation_protocol_v1/frozen.json',
        'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv',
        'data/cmose_cache/pilot_inputs_v1/cmose_group_disjoint_scaler.json',
        'data/cmose_cache/pilot_inputs_v1/cmose_report.json',
        'data/cmose_cache/audio_text_v1/metadata.json', 'data/cmose_cache/visual_v1/metadata.json'}
    require(set(sig['sources']) == expected_sources, f'{mode}: source inventory differs')
    for name, sha in sig['sources'].items():
        require(pilot.sha256(ROOT/name) == sha, f'{mode}: source changed {name}')
    require(trainer.verified_complete(folder, sig), f'{mode}: incomplete')
    report = pilot.read_json(folder/'validation.json')
    require(report['train_ids'] == [r['sample_id'] for r in train], f'{mode}: training IDs differ')
    history = pilot.read_json(folder/'history.json')
    epochs = pilot.read_json(folder/'predictions_by_epoch.json')
    nsteps = math.ceil(len(train)/cfg['batch_size'])
    require(0 < len(history) == len(epochs) == report['epochs'] <= cfg['max_epochs'],
            f'{mode}: epoch counts differ')
    best, stale = 0, 0
    best_score = None
    for i, (row, predictions) in enumerate(zip(history, epochs)):
        require(stale < cfg['patience'], f'{mode}: ran beyond early stopping')
        require(row['epoch'] == i+1 and row['updates'] == (i+1)*nsteps,
                f'{mode}: epoch/update counts differ')
        order = np.random.default_rng(cfg['seed']+i).permutation(len(train))
        ordered = [train[k] for k in order]
        require(row['order_sha256'] == pilot.json_digest([r['sample_id'] for r in ordered]),
                f'{mode}: training order differs')
        require(len(row['steps']) == nsteps, f'{mode}: incorrect epoch length')
        for j, step in enumerate(row['steps']):
            batch = ordered[j*cfg['batch_size']:(j+1)*cfg['batch_size']]
            # The pilot verifier checks loss coefficients and gradient finiteness.
            verify_history([dict(step, update=1)], mode, 1, len(batch))
            require(step['update'] == j+1, f'{mode}: step number differs')
            support = [len(batch)] + [sum(r[k] == 'True' for r in batch) for k in ('audio_mask','text_mask')]
            require(step['expert_support'] == support, f'{mode}: expert supports differ')
        for section in ('raw', 'weighted'):
            for key, value in row['train_means'][section].items():
                expected = sum(s[section][key]*s['batch_size'] for s in row['steps'])/len(train)
                require(math.isfinite(value) and abs(value-expected) < 1e-10,
                        f'{mode}: epoch training mean differs')
        _, diag = verify_predictions(predictions, val, mode)
        require(diag == row['diagnostics'], f'{mode}: epoch diagnostics differ')
        require(math.isfinite(row['validation_loss']) and row['validation_loss'] >= 0,
                f'{mode}: invalid validation loss')
        score = (diag['overall']['macro_f1'], diag['overall']['balanced_accuracy'])
        if best_score is None or score > best_score:
            best, best_score, stale = i+1, score, 0
        else:
            stale += 1
    require(len(history) == cfg['max_epochs'] or stale == cfg['patience'], f'{mode}: ended early')
    require(report['best_epoch'] == best and report['updates'] == len(history)*nsteps,
            f'{mode}: chosen checkpoint differs')
    require(report['diagnostics'] == history[best-1]['diagnostics']
            and report['validation_loss'] == history[best-1]['validation_loss']
            and report['validation_rows'] == len(val), f'{mode}: best report differs')
    best_records = pilot.read_json(folder/'validation_predictions.json')
    require(best_records == epochs[best-1], f'{mode}: exported predictions differ from best epoch')
    resume = torch.load(folder/'resume.pt', map_location='cpu', weights_only=True)
    checkpoint = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
    require(resume['signature'] == sig == checkpoint['signature'] and checkpoint['epoch'] == best
            and resume['epoch'] == len(history) and resume['best_epoch'] == best
            and resume['bad_epochs'] == stale, f'{mode}: checkpoint metadata differs')
    require(resume['history'] == history and resume['predictions_by_epoch'] == epochs,
            f'{mode}: checkpoint history differs')
    require(resume['initial_state_sha256'] == report['initial_state_sha256'], f'{mode}: init differs')
    for name, weight in checkpoint['model'].items():
        require(torch.isfinite(weight).all().item()
                and torch.equal(weight, resume['best_model'][name]), f'{mode}: best weight differs {name}')
    require(all(torch.isfinite(w).all().item() for w in resume['model'].values()),
            f'{mode}: nonfinite terminal weights')
    # Visual branch is exercised on every update. Other experts may be absent in whole batches.
    visual_id = resume['optimizer']['param_groups'][0]['params'][0]
    require(int(resume['optimizer']['state'][visual_id]['step']) == report['updates'],
            f'{mode}: optimizer update count differs')
    # Comparisons are positional; file order may differ despite valid IDs and labels.
    ordered_best, _ = verify_predictions(best_records, val, mode)
    return report, ordered_best


def summarize(output, smoke=False, archive=None):
    frozen = pilot.read_json(pilot.inputs.PROTOCOL/'frozen.json')
    manifest = pilot.inputs.PROTOCOL/'cmose_group_disjoint.csv'
    require(pilot.sha256(manifest) == frozen['outputs'][manifest.name], 'Protocol fingerprint differs')
    train = pilot.inputs.rows('cmose_group_disjoint', 'train')
    val = pilot.inputs.rows('cmose_group_disjoint', 'validation')
    require((len(train), len(val)) == (8180,1870), 'Protocol population differs')
    if smoke:
        train, val = pilot.smoke_rows(train, 1), pilot.smoke_rows(val, 2)
    reports, records, files = {}, {}, {}
    for mode in trainer.MODES:
        report, pred = verify_mode(output, mode, smoke, train, val)
        if reports:
            reference = reports['uniform']
            require(report['initial_state_sha256'] == reference['initial_state_sha256'], 'Initial states differ')
            require({k:v for k,v in report['signature'].items() if k != 'mode'} ==
                    {k:v for k,v in reference['signature'].items() if k != 'mode'}, 'Shared configuration differs')
        reports[mode], records[mode] = report, pred
        for name in (*trainer.ARTIFACTS, 'validation.json'):
            files[f'{mode}/{name}'] = pilot.sha256(output/mode/name)
    # This already-verified historical baseline uses the same validation IDs and labels.
    ref = pilot.read_json(REFERENCE/'validation.json')
    pred = pilot.read_json(REFERENCE/'validation_predictions.json')
    reference_metrics = classification_metrics([r['target'] for r in pred], [r['prediction'] for r in pred])
    require(ref['signature']['seed'] == SEED and ref['signature']['mode'] == 'visual'
            and ref['signature']['protocol_manifest_sha256'] == pilot.sha256(manifest)
            and reference_metrics == ref['validation'], 'Visual reference protocol or metrics differ')
    reference_by_id = {r['sample_id']:r for r in pred}
    full_val = pilot.inputs.rows('cmose_group_disjoint','validation')
    require(len(reference_by_id) == len(pred) == len(full_val)
            and set(reference_by_id) == {r['sample_id'] for r in full_val}, 'Visual reference IDs differ')
    require(all(reference_by_id[r['sample_id']]['target'] == int(r['label_id']) for r in full_val),
            'Visual reference targets differ')
    aligned = [reference_by_id[r['sample_id']] for r in val]
    result = dict(version='cmose_emoe_weighted_v1', smoke=smoke, seed=SEED,
                  training_rows=len(train), validation_rows=len(val),
                  modes={m: {k:r[k] for k in ('epochs','updates','best_epoch','validation_loss','diagnostics')}
                         for m,r in reports.items()}, paired_differences={},
                  historical_visual=dict(best_epoch=ref['best_epoch'], full_validation=reference_metrics,
                                         scope='Historical independent visual CE, same split and seed'),
                  against_historical_visual={m:paired_comparison(rows,aligned) for m,rows in records.items()})
    for i, mode in enumerate(trainer.MODES):
        for ref_mode in trainer.MODES[:i]:
            result['paired_differences'][f'{mode}_minus_{ref_mode}'] = paired_comparison(records[mode],records[ref_mode])
    for name in ('validation.json','validation_predictions.json'):
        dest = output/'historical_visual'/name
        dest.parent.mkdir(exist_ok=True)
        save_json_atomic(dest, pilot.read_json(REFERENCE/name))
        files[f'historical_visual/{name}'] = pilot.sha256(dest)
    result['verified_file_sha256'] = files
    save_json_atomic(output/'comparison.json', result)
    if archive:
        export_archive(output, archive, dict(files, **{'comparison.json':pilot.sha256(output/'comparison.json')}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42,43,44), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    SEED = args.seed
    REFERENCE = ROOT/f'results/colab_group_disjoint_comparison_v1/{SEED}/visual'
    result = summarize(args.output, args.smoke, args.archive)
    print(f"Verified {len(result['modes'])} modes, all epochs and chosen checkpoints", flush=True)
