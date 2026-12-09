"""Exercise the actual packaged notebook smoke, export, audit and rejection paths."""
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
from tools.audit_low_engagement_download import audit
from tools import summarize_low_engagement as verifier
runner=verifier.runner


def main():
    colab=ROOT/'colab';nb=colab/'cmose_low_engagement_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_bytes())['cells'] if c['cell_type']=='code']
    for c in cells:compile(c,nb.name,'exec')
    dest=ROOT/'results/low_engagement_delivery_v1';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'store'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',hashlib=hashlib,json=json,
                   shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        try:scope['run_stage']('training')
        except RuntimeError as e:assert 'GPU' in str(e)
        else:raise AssertionError('Full CPU training accepted')
        project=scope['project'];archive=store/'smoke_evidence.zip'
        cmp=json.loads((store/'smoke/comparison.json').read_bytes())
        assert cmp['train_rows']==8 and cmp['validation_rows']==16
        for m,r in cmp['models'].items():
            assert r['epochs']==2 and r['optimizer_updates']==4 and r['training_views']==32
        with zipfile.ZipFile(archive) as z:
            assert len(z.namelist())==26 and z.testzip() is None
            for n,sha in cmp['verified_file_sha256'].items():assert hashlib.sha256(z.read(n)).hexdigest()==sha
        audit(archive,work/'audit',smoke=True)
        try:audit(archive,work/'refuse_smoke',smoke=False)
        except ValueError as e:assert 'signature differs' in str(e)
        else:raise AssertionError('Smoke accepted as full')
        cmd=[sys.executable,'40_train_low_engagement.py','--model','openface','--device','cpu','--smoke','--output',str(store/'smoke')]
        reused=subprocess.run(cmd,cwd=project,capture_output=True,check=True)
        assert b'Verified completed' in reused.stdout
        gate=[sys.executable,'tools/summarize_low_engagement.py','--output',str(store/'smoke'),'--smoke','--require-device','cpu']
        subprocess.run(gate,cwd=project,capture_output=True,check=True)
        sigfile=store/'smoke/openface/run.json';original=sigfile.read_bytes();changed=json.loads(original);changed['environment']['torch']='different-runtime'
        try:
            sigfile.write_text(json.dumps(changed));refused=subprocess.run(gate,cwd=project,capture_output=True)
            assert refused.returncode!=0 and b'Smoke environment differs' in refused.stderr
        finally:sigfile.write_bytes(original)
        source=project/'configs/cmose_low_engagement_pilot_v1.json';old=source.read_bytes();changed=json.loads(old);changed['learning_rate']=.002
        try:
            source.write_text(json.dumps(changed));refused=subprocess.run(cmd,cwd=project,capture_output=True)
            assert refused.returncode!=0 and b'Existing run differs' in refused.stderr
        finally:source.write_bytes(old)
        source=project/'cmose_low_engagement.py';old=source.read_bytes()
        try:
            source.write_bytes(old+b'\n');refused=subprocess.run(gate,cwd=project,capture_output=True)
            assert refused.returncode!=0 and b'Source fingerprint' in refused.stderr
        finally:source.write_bytes(old)
        path=store/'smoke/openface/validation_predictions.json'
        with path.open('ab') as f:f.write(b' ')
        refused=subprocess.run(cmd,cwd=project,capture_output=True)
        assert refused.returncode!=0 and b'Completed artifact changed' in refused.stderr
        full=subprocess.run([sys.executable,'40_train_low_engagement.py','--model','i3d','--device','cpu','--output',str(work/'full')],cwd=project,capture_output=True)
        assert full.returncode!=0 and b'Full training requires Colab GPU' in full.stderr
        report=dict(status='passed',scope='Actual extracted package, real tiny input smoke only; no full local training',
            runs=3,train_rows=8,validation_rows=16,epochs=2,updates_per_model=4,training_views_per_model=32,
            notebook_cells_compiled=True,all_epochs_CE_metrics_AP_selection_and_optimizer_verified=True,
            probability_average_and_paired_cases_recomputed=True,shared_initial_components_matched=True,
            eight_original_input_CPU_replays_per_model=True,sklearn_metrics_cross_checked=True,
            returned_archive_audit=True,smoke_rejected_as_full=True,full_cpu_training_blocked=True,
            runtime_gate_and_tamper_rejected=True,completed_reuse=True,changed_configuration_rejected=True,
            changed_source_rejected=True,damaged_predictions_rejected=True,
            parameters={m:r['parameter_count'] for m,r in cmp['models'].items()},
            package_sha256=scope['expected'],notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    runner.save_json_atomic(dest/'verification.json',report)
    print('Packaged low-engagement smoke and evidence audit passed.',flush=True)


if __name__=='__main__':main()
