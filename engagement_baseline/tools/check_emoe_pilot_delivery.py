"""Run the packaged notebook's setup and five smoke modes only, in an isolated CPU workspace."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cmose_training_io import save_json_atomic


def main():
    colab = ROOT / 'colab'
    notebook = colab / 'cmose_emoe_pilot_v1.ipynb'
    cells = [''.join(c['source']) for c in json.loads(notebook.read_text(encoding='utf-8'))['cells']
             if c['cell_type'] == 'code']
    for code in cells:
        compile(code, notebook.name, 'exec')
    evidence_dir = ROOT / 'results/emoe_pilot_delivery_v1'
    evidence_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=evidence_dir) as tmp:
        work = Path(tmp)
        store = work / 'results'
        scope = dict(DRIVE=colab, WORK=work, STORE=store, DEVICE='cpu', Path=Path, tempfile=tempfile,
                     sys=sys, hashlib=hashlib, shutil=shutil, subprocess=subprocess, zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c), scope)
        exec(next(c for c in cells if 'def run_stage(' in c), scope)
        project = scope['project']
        smoke = store / 'smoke'
        archive = store / 'verified_smoke.zip'
        subprocess.run([sys.executable, 'tools/summarize_emoe_pilot.py', '--output', str(smoke),
                        '--smoke', '--archive', str(archive)], cwd=project, check=True)
        with zipfile.ZipFile(archive) as zipped:
            assert zipped.testzip() is None
            comparison = json.loads(zipped.read('comparison.json'))
            for name, sha in comparison['verified_file_sha256'].items():
                assert hashlib.sha256(zipped.read(name)).hexdigest() == sha
        result_file = smoke / 'uniform/validation.json'
        previous = result_file.stat().st_mtime_ns
        rerun = subprocess.run([sys.executable, '27_train_cmose_emoe_pilot.py', '--output', str(smoke),
                                '--device', 'cpu', '--mode', 'uniform', '--smoke'],
                               cwd=project, capture_output=True, check=True)
        assert b'Verified completed mode' in rerun.stdout and result_file.stat().st_mtime_ns == previous
        # Damage only a temporary copy's prediction file and confirm the exporter rejects it.
        with (smoke / 'uniform/validation_predictions.json').open('ab') as f:
            f.write(b' ')
        refused = subprocess.run([sys.executable, 'tools/summarize_emoe_pilot.py', '--output',
                                  str(smoke), '--smoke'], cwd=project, capture_output=True)
        assert refused.returncode != 0 and b'SHA256 mismatch' in refused.stderr
        assert (comparison['training_samples_per_mode'], comparison['validation_samples_per_mode'],
                comparison['updates_per_mode']) == (8, 16, 2)
        assert len(comparison['modes']) == 5 and len(comparison['paired_differences']) == 10
        report = dict(status='passed', stage='CPU packaged smoke only', artifacts=scope['expected'],
                      notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
                      mode_names=list(comparison['modes']), train_per_mode=8, validation_per_mode=16,
                      updates_per_mode=2, comparison_pairs=10, completed_run_reused=True,
                      damaged_prediction_rejected=True, verified_archive_files=1+len(comparison['verified_file_sha256']))
    save_json_atomic(evidence_dir / 'verification.json', report)
    print('Packaged CPU delivery checks passed.', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    main()
