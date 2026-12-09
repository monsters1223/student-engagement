"""Execute six tiny runs from the shipped notebook, then export/audit controls."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.audit_low_stability_download import audit
from tools.analyze_low_stability import pilot
from cmose_training_io import save_json_atomic


def main():
    colab=ROOT/'colab';nb=colab/'cmose_low_stability_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_bytes())['cells'] if c['cell_type']=='code']
    for c in cells:compile(c,nb.name,'exec')
    dest=ROOT/'results/low_stability_delivery_v1';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'store'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',PLOT_PYTHON='D:/miniconda3/envs/d2l/python.exe',
            hashlib=hashlib,json=json,shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        try:scope['run_stage']('training')
        except RuntimeError as e:assert 'GPU' in str(e)
        else:raise AssertionError('Full CPU training accepted')
        project=scope['project'];archive=store/'smoke_controls.zip';result=pilot.read_json(store/'smoke/stability.json')
        assert result['status']=='smoke_only' and result['stable_candidate'] is None and result['conditions'] is None
        assert result['seeds']==[42,43,44] and result['quality_counts']
        for seed in (43,44):
            for name in ('coupled','i3d','openface'):
                report=pilot.read_json(store/f'smoke/{seed}/{name}/validation.json')
                assert report['epochs']==2 and report['optimizer_updates']==4 and report['training_views']==32
                assert report['signature']['seed']==seed and report['signature']['config']['seed']==seed
        assert not (store/'smoke/42').exists()
        audit(archive,work/'audit',smoke=True)
        try:audit(archive,work/'refuse_smoke',smoke=False)
        except ValueError as e:assert 'Smoke/full' in str(e)
        else:raise AssertionError('Smoke accepted as full')
        cmd=[sys.executable,'41_train_low_stability.py','--seed','43','--model','openface','--device','cpu','--smoke','--output',str(store/'smoke')]
        reused=subprocess.run(cmd,cwd=project,capture_output=True,check=True)
        assert b'Verified completed 43 openface' in reused.stdout
        gate=[sys.executable,'tools/verify_low_stability_runs.py','--output',str(store/'smoke'),'--gate','cpu']
        subprocess.run(gate,cwd=project,capture_output=True,check=True)
        source=project/'configs/cmose_low_stability_v1.json';old=source.read_bytes();changed=json.loads(old);changed['mean_ap_gain_min']=.03
        try:
            source.write_text(json.dumps(changed));refused=subprocess.run(cmd,cwd=project,capture_output=True)
            assert refused.returncode!=0 and b'Existing run differs' in refused.stderr
        finally:source.write_bytes(old)
        source=project/'low_stability.py';old=source.read_bytes()
        try:
            source.write_bytes(old+b'\n');refused=subprocess.run(gate,cwd=project,capture_output=True)
            assert refused.returncode!=0 and b'Source fingerprint' in refused.stderr
        finally:source.write_bytes(old)
        source=project/'references/low_stability_v1/seed42.zip';old=source.read_bytes()
        try:
            source.write_bytes(old+b' ')
            refused=subprocess.run([sys.executable,'tools/analyze_low_stability.py','--output',str(work/'bad_reference'),'--reference-only'],cwd=project,capture_output=True)
            assert refused.returncode!=0 and b'Pinned seed42 reference archive changed' in refused.stderr
        finally:source.write_bytes(old)
        source=store/'smoke/43/openface/validation_predictions.json'
        with source.open('ab') as f:f.write(b' ')
        refused=subprocess.run(cmd,cwd=project,capture_output=True)
        assert refused.returncode!=0 and b'Completed artifact changed' in refused.stderr
        refused=subprocess.run([sys.executable,'41_train_low_stability.py','--seed','44','--model','i3d','--device','cpu','--output',str(work/'full')],cwd=project,capture_output=True)
        assert refused.returncode!=0 and b'Full training requires Colab GPU' in refused.stderr
        refused=subprocess.run([sys.executable,'41_train_low_stability.py','--seed','42','--model','i3d','--device','cpu','--smoke','--output',str(work/'bad42')],cwd=project,capture_output=True)
        assert refused.returncode!=0 and b'invalid choice' in refused.stderr
        verification=dict(status='passed',scope='Actual packaged six-model 8train/16val/2epoch CPU smoke; no full local training',
            reference42_reused_not_retrained=True,new_seed_signatures_verified=True,six_runs_all_epochs_verified=True,
            stability_conditions_null_for_smoke=True,pr_fixed_epoch_quality_ensemble_controls_recomputed=True,
            returned_archive_verified=True,eight_original_CPU_replays_per_new_model=True,PNG_SVG_generated=True,
            smoke_rejected_as_full=True,CPU_full_rejected=True,seed42_training_rejected=True,
            current_runtime_smoke_gate=True,completed_reuse=True,source_config_reference_prediction_tamper_rejected=True,
            patch_sha256=scope['expected'],notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    save_json_atomic(dest/'verification.json',verification)
    print('Packaged six-run stability delivery verified.',flush=True)


if __name__=='__main__':main()
