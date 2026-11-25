"""Verify five matched EMOE validation runs and optionally export their evidence."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cmose_training_io import replace_file
from data_protocol import classification_metrics
from emoe_pilot_diagnostics import summarize_predictions

PROTOCOL = 'cmose_group_disjoint'
MANIFEST = Path('data/protocols/data_evaluation_protocol_v1') / (PROTOCOL + '.csv')
MODES = ('uniform', 'routed', 'balance', 'distill', 'full')
ARTIFACTS = ('run.json', 'history.json', 'final.pt', 'validation_predictions.json')
METRICS = ('accuracy', 'macro_f1', 'balanced_accuracy', 'ordinal_mae')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                         allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def read_protocol(smoke):
    path = ROOT / MANIFEST
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    frozen = json.loads(path.with_name('frozen.json').read_bytes())
    require(digest == frozen['outputs'][path.name], 'Frozen group-disjoint manifest SHA256 mismatch')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['split'] in ('train', 'validation')]
    train = [r for r in rows if r['split'] == 'train']
    validation = [r for r in rows if r['split'] == 'validation']
    require((len(train), len(validation)) == (8180, 1870), 'Unexpected frozen split counts')

    def smoke_rows(split_rows, count):
        selected = []
        for label in map(str, range(4)):
            for available in ('False', 'True'):
                matches = [r for r in split_rows if r['label_id'] == label
                           and r['audio_mask'] == r['text_mask'] == available]
                require(len(matches) >= count, 'Incomplete smoke stratum')
                selected.extend(matches[:count])
        return selected

    if smoke:
        train = smoke_rows(train, 1)
        validation = smoke_rows(validation, 2)
    else:
        indices = np.random.default_rng(42).permutation(len(train))[:1024]
        train = [train[i] for i in indices]
    return digest, train, validation


def verify_history(history, mode, updates, batch_size):
    require(len(history) == updates, f'{mode}: incorrect history length')
    for i, step in enumerate(history, 1):
        require((step['update'], step['batch_size']) == (i, batch_size),
                f'{mode}: invalid update number or size at step {i}')
        raw, weighted = step['raw'], step['weighted']
        for key, coefficient in (
                ('fused_ce', 1), ('expert_ce', 1),
                ('entropy', .1 if mode in ('balance', 'full') else 0),
                ('similarity', .01 if mode in ('balance', 'full') else 0),
                ('distill', .1 if mode in ('distill', 'full') else 0)):
            require(math.isclose(weighted[key], coefficient * raw[key], rel_tol=1e-5, abs_tol=1e-8),
                    f'{mode}: incorrect weight for {key} at update {i}')
        require(math.isclose(sum(weighted.values()), raw['total'], rel_tol=1e-5, abs_tol=1e-7),
                f'{mode}: weighted objective does not match total at update {i}')
        gradient = step['gradient_l2']
        require(all(math.isfinite(v) and v >= 0 for v in gradient.values()),
                f'{mode}: invalid gradient at update {i}')
        if mode == 'uniform':
            require(gradient['router'] == 0, f'{mode}: unexpected router gradient at update {i}')


def verify_predictions(records, validation, mode):
    diagnostics = summarize_predictions(records)
    by_id = {r['sample_id']: r for r in records}
    require(set(by_id) == {r['sample_id'] for r in validation}, f'{mode}: validation ID mismatch')
    ordered = [by_id[r['sample_id']] for r in validation]
    for r, expected in zip(ordered, validation):
        mask = [expected[key] == 'True' for key in ('visual_mask', 'audio_mask', 'text_mask')]
        require((r['target'], r['mask'], r['modality_state']) ==
                (int(expected['label_id']), mask, expected['modality_state']),
                f"{mode}: frozen label/mask/state mismatch for {r['sample_id']}")
        if mode == 'uniform':
            target = [float(valid) / sum(mask) for valid in mask]
            require(all(abs(w - t) <= 1e-6 for w, t in zip(r['weights'], target)),
                    f"uniform: unequal available expert weights for {r['sample_id']}")
    return ordered, diagnostics


def load_mode(output, mode, smoke, manifest_digest, train, validation):
    folder = output / mode
    summary_bytes = (folder / 'validation.json').read_bytes()
    report = json.loads(summary_bytes)
    checksum = report.pop('summary_sha256')
    require(checksum == json_digest(report), f'{mode}: invalid validation report SHA256')
    require(report['status'] == 'complete', f'{mode}: incomplete validation')
    files = report['artifact_sha256']
    require(set(files) == set(ARTIFACTS), f'{mode}: invalid completion artifact list')
    loaded = {}
    for name in ARTIFACTS:
        with (folder / name).open('rb') as stream:
            if name.endswith('.json'):
                payload = stream.read()
                loaded[name] = json.loads(payload)
                actual = hashlib.sha256(payload).hexdigest()
            else:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(actual == files[name], f'{mode}: {name} SHA256 mismatch')
    sig = report['signature']
    require(loaded['run.json'] == sig, f'{mode}: saved signature differs')
    updates, batch_size = (2, 4) if smoke else (32, 32)
    require((sig['version'], sig['protocol'], sig['mode'], sig['seed']) ==
            ('cmose_emoe_pilot_v1', PROTOCOL, mode, 42), f'{mode}: unexpected pilot signature')
    require(sig['smoke'] is smoke, f'{mode}: smoke/production mismatch')
    require(smoke or sig['device'] == 'cuda', f'{mode}: production requires CUDA')
    require(sig['sources'].get(MANIFEST.as_posix()) == manifest_digest,
            f'{mode}: signature omits or differs from frozen group manifest')
    require((sig['updates'], sig['batch_size'], report['updates']) == (updates, batch_size, updates),
            f'{mode}: update budget mismatch')
    require(re.fullmatch(r'[0-9a-f]{64}', report['initial_state_sha256']),
            f'{mode}: invalid initialization SHA256')
    train_ids = [r['sample_id'] for r in train]
    actual_ids = report['train_ids']
    require(len(actual_ids) == len(train_ids) and set(actual_ids) == set(train_ids),
            f'{mode}: training sample IDs differ from protocol')
    require(actual_ids == train_ids, f'{mode}: training order differs from pilot specification')
    require((sig['optimizer'], sig['learning_rate'], sig['weight_decay'], sig['checkpoint']) ==
            ('AdamW', .001, .001, 'terminal'), f'{mode}: optimizer or checkpoint rule differs')
    verify_history(loaded['history.json'], mode, updates, batch_size)
    records, diagnostics = verify_predictions(loaded['validation_predictions.json'], validation, mode)
    require(report['validation_rows'] == len(records), f'{mode}: validation count mismatch')
    require(math.isfinite(report['validation_loss']) and report['validation_loss'] >= 0,
            f'{mode}: invalid validation loss')
    require(diagnostics == report['diagnostics'], f'{mode}: diagnostics differ from predictions')
    hashes = {f'{mode}/{name}': value for name, value in files.items()}
    hashes[f'{mode}/validation.json'] = hashlib.sha256(summary_bytes).hexdigest()
    return report, records, hashes


def metric_delta(left, right, keys):
    return {k: left[k] - right[k] if left[k] is not None and right[k] is not None else None
            for k in keys}


def paired_metrics(records, reference):
    if not records:
        return None
    labels = [r['target'] for r in records]
    preds = [r['prediction'] for r in records]
    refs = [r['prediction'] for r in reference]
    lhs = classification_metrics(labels, preds)
    rhs = classification_metrics(labels, refs)
    per_class = [
        {'label': a['label'], 'support': a['support'], **metric_delta(a, b, ('precision', 'recall', 'f1'))}
        for a, b in zip(lhs['per_class'], rhs['per_class'])]
    return {'n': len(records), **metric_delta(lhs, rhs, METRICS), 'per_class': per_class,
            'correct_only_mode': sum(c == y and b != y for c, b, y in zip(preds, refs, labels)),
            'correct_only_reference': sum(c != y and b == y for c, b, y in zip(preds, refs, labels))}


def paired_comparison(records, reference):
    def subset(indices):
        return paired_metrics([records[i] for i in indices], [reference[i] for i in indices])

    # Keep the two unsupported validation patterns visible in the comparison.
    masks = {name: [] for name in ('V', 'V+A', 'V+T', 'V+A+T')}
    states = {}
    for i, row in enumerate(records):
        mask = '+'.join(name for name, valid in zip(('V', 'A', 'T'), row['mask']) if valid)
        masks[mask].append(i)
        states.setdefault(row['modality_state'], []).append(i)
    return {'overall': paired_metrics(records, reference),
            'by_mask': {k: subset(ids) for k, ids in masks.items()},
            'by_modality_state': {k: subset(ids) for k, ids in states.items()}}


def export_archive(output, archive, hashes):
    require(archive.resolve() not in {(output / name).resolve() for name in hashes},
            'Archive path collides with a verified file')
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=archive.parent, suffix='.partial', delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
            for name, expected in hashes.items():
                digest = hashlib.sha256()
                with (output / name).open('rb') as source, zipped.open(name, 'w') as dest:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        dest.write(block)
                        digest.update(block)
                require(digest.hexdigest() == expected, f'{name} changed during export')
        replace_file(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)


def summarize(output, smoke=False, archive=None):
    manifest_digest, train, validation = read_protocol(smoke)
    reports, predictions, hashes = {}, {}, {}
    for mode in MODES:
        report, records, verified = load_mode(output, mode, smoke, manifest_digest, train, validation)
        if reports:
            base = reports['uniform']
            for key in ('train_ids', 'initial_state_sha256'):
                require(report[key] == base[key], f'{mode}: incomparable {key}')
            def shared_signature(r):
                return {k: v for k, v in r['signature'].items() if k != 'mode'}
            require(shared_signature(base) == shared_signature(report), f'{mode}: incomparable signature')
        reports[mode], predictions[mode] = report, records
        hashes.update(verified)
    comparison = {
        'protocol': PROTOCOL, 'seed': 42, 'smoke': smoke, 'device': reports['uniform']['signature']['device'],
        'updates_per_mode': reports['uniform']['updates'], 'training_samples_per_mode': len(train),
        'validation_samples_per_mode': len(validation), 'frozen_manifest_sha256': manifest_digest,
        'initial_state_sha256': reports['uniform']['initial_state_sha256'],
        'ordered_train_ids_sha256': json_digest(reports['uniform']['train_ids']),
        'modes': {mode: {'validation_loss': r['validation_loss'], **r['diagnostics']}
                  for mode, r in reports.items()},
        'paired_differences': {}, 'verified_file_sha256': dict(hashes),
    }
    for index, mode in enumerate(MODES):
        for reference in MODES[:index]:
            comparison['paired_differences'][f'{mode}_minus_{reference}'] = paired_comparison(
                predictions[mode], predictions[reference])
    content = json.dumps(comparison, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')
    with tempfile.NamedTemporaryFile(dir=output, suffix='.partial', delete=False) as temp:
        temporary = Path(temp.name)
        temp.write(content)
    try:
        replace_file(temporary, output / 'comparison.json')
    finally:
        temporary.unlink(missing_ok=True)
    if archive:
        hashes['comparison.json'] = hashlib.sha256(content).hexdigest()
        export_archive(output, archive, hashes)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Parent of the five mode directories')
    parser.add_argument('--smoke', action='store_true', help='Require the bounded smoke dataset and budget')
    parser.add_argument('--archive', type=Path, help='Atomically write a ZIP of verified files')
    args = parser.parse_args()
    result = summarize(args.output, args.smoke, args.archive)
    print(f"Verified {len(MODES)} modes on {result['validation_samples_per_mode']} validation rows each")


if __name__ == '__main__':
    main()
