"""Exercise the actual delivered notebook and ZIP with four CPU smoke runs."""
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cmose_training_io import save_json_atomic


def main():
    colab = ROOT/'colab'
    notebook = colab/'cmose_emoe_multiepoch_v1.ipynb'
    cells = [''.join(c['source']) for c in json.loads(notebook.read_text(encoding='utf-8'))['cells']
             if c['cell_type']=='code']
    for code in cells:
        compile(code, notebook.name, 'exec')
    evidence = ROOT/'results/emoe_multiepoch_delivery_v1'
    evidence.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=evidence) as tmp:
        work, store = Path(tmp), Path(tmp)/'results'
        scope = dict(DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',Path=Path,tempfile=tempfile,
                     sys=sys,hashlib=hashlib,shutil=shutil,subprocess=subprocess,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        project, smoke = scope['project'], store/'smoke'
        archive = store/'verified_smoke.zip'
        summarize = [sys.executable,'tools/summarize_emoe_multiepoch.py','--output',str(smoke),'--smoke']
        subprocess.run([*summarize,'--archive',str(archive)],cwd=project,check=True)
        with zipfile.ZipFile(archive) as zipped:
            assert zipped.testzip() is None
            comparison = json.loads(zipped.read('comparison.json'))
            for name, sha in comparison['verified_file_sha256'].items():
                assert hashlib.sha256(zipped.read(name)).hexdigest()==sha
            assert len(zipped.namelist())==31
        result_file = smoke/'uniform/validation.json'
        previous = result_file.stat().st_mtime_ns
        command = [sys.executable,'28_train_cmose_emoe_multiepoch.py','--output',str(smoke),
                   '--device','cpu','--mode','uniform','--smoke']
        rerun = subprocess.run(command,cwd=project,capture_output=True,check=True)
        assert b'Verified completed uniform' in rerun.stdout and result_file.stat().st_mtime_ns==previous
        # Valid records need not be in manifest order. Reorder a consistent temporary
        # run (including its checkpoint and checksums); paired results must not change.
        trainer = importlib.import_module('28_train_cmose_emoe_multiepoch')
        folder = smoke/'uniform'
        epochs = [list(reversed(rows)) for rows in trainer.pilot.read_json(folder/'predictions_by_epoch.json')]
        report = trainer.pilot.read_json(result_file)
        save_json_atomic(folder/'predictions_by_epoch.json',epochs)
        save_json_atomic(folder/'validation_predictions.json',epochs[report['best_epoch']-1])
        state = torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        state['predictions_by_epoch'] = epochs
        trainer.checkpoint(folder/'resume.pt',state)
        report['artifact_sha256'] = {n:trainer.pilot.sha256(folder/n) for n in trainer.ARTIFACTS}
        report.pop('summary_sha256')
        report['summary_sha256'] = trainer.pilot.json_digest(report)
        save_json_atomic(result_file,report)
        subprocess.run(summarize,cwd=project,check=True)
        reordered = trainer.pilot.read_json(smoke/'comparison.json')
        for key in ('paired_differences','against_historical_visual'):
            assert reordered[key]==comparison[key]
        with (smoke/'uniform/validation_predictions.json').open('ab') as stream:
            stream.write(b' ')
        refused = subprocess.run(summarize,cwd=project,capture_output=True)
        assert refused.returncode!=0 and b'Completed artifact changed' in refused.stderr
        assert (comparison['training_rows'],comparison['validation_rows'])==(8,16)
        assert len(comparison['modes'])==4 and len(comparison['paired_differences'])==6
        assert all(r['epochs']==2 and r['updates']==4 for r in comparison['modes'].values())
        report = dict(status='passed',stage='CPU packaged smoke only',artifacts=scope['expected'],
                      notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
                      mode_names=list(comparison['modes']),train_per_mode=8,validation_per_mode=16,
                      epochs_per_mode=2,updates_per_mode=4,comparison_pairs=6,
                      historical_visual_comparisons=4,completed_run_reused=True,
                      reordered_predictions_preserve_comparisons=True,
                      damaged_prediction_rejected=True,verified_archive_files=31)
    save_json_atomic(evidence/'verification.json',report)
    print('Packaged multi-epoch CPU delivery checks passed.',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    main()
