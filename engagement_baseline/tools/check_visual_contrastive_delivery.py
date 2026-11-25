"""Run real tiny nine-arm smoke using the actual extracted notebook package."""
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
from tools.audit_visual_contrastive_download import audit
from tools import summarize_visual_contrastive as verifier
runner=verifier.runner


def main():
    colab=ROOT/'colab';nb=colab/'cmose_visual_contrastive_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    for c in cells:compile(c,nb.name,'exec')
    dest=ROOT/'results/visual_contrastive_delivery_v1';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'store'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',hashlib=hashlib,json=json,
                   shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        try:scope['run_stage']('training')
        except RuntimeError as e:assert 'GPU' in str(e)
        else:raise AssertionError('Complete CPU training was not blocked')
        initial=[]
        for seed in (42,43,44):
            comparison=runner.pilot.read_json(store/f'smoke/{seed}/comparison.json')
            assert comparison['train_rows']==8 and comparison['validation_rows']==16
            hashes=[];augment=[]
            for mode,r in comparison['modes'].items():
                assert r['epochs']==2 and r['optimizer_updates']==4 and r['training_views']==32
                report=runner.pilot.read_json(store/f'smoke/{seed}/{mode}/validation.json');hashes.append(report['initial_sha256'])
                h=runner.pilot.read_json(store/f'smoke/{seed}/{mode}/history.json')
                if mode!='ce':augment.append([x['augmentation_sha256'] for x in h])
            assert len(set(hashes))==1;initial.append(hashes[0]);assert augment[0]==augment[1]
            with zipfile.ZipFile(store/f'smoke/seed{seed}.zip') as z:
                assert len(z.namelist())==22 and z.testzip() is None
                for name,sha in comparison['verified_file_sha256'].items():assert hashlib.sha256(z.read(name)).hexdigest()==sha
        assert len(set(initial))==3
        # Use the same outer export shape as the final notebook; mark audit as smoke explicitly.
        archive=work/'cmose_visual_contrastive_comparison_v1.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
            for seed in (42,43,44):z.write(store/f'smoke/seed{seed}.zip',f'seed{seed}.zip')
        audit(archive,work/'audit',smoke=True)
        # Full-result audit must reject this exact small archive.
        try:audit(archive,work/'refuse_smoke',smoke=False)
        except ValueError as e:assert 'signature differs' in str(e)
        else:raise AssertionError('Smoke accepted as full study')
        cmd=[sys.executable,'37_train_visual_contrastive.py','--seed','42','--mode','aug_supcon',
             '--device','cpu','--smoke','--output',str(store/'smoke/42')]
        reused=subprocess.run(cmd,cwd=scope['project'],capture_output=True,check=True)
        assert b'Verified completed' in reused.stdout
        config=scope['project']/'configs/baseline_pilot_v1.json';old=config.read_bytes();changed=json.loads(old)
        changed['cmose']['backbone']['dropout']=.4;config.write_text(json.dumps(changed))
        refused=subprocess.run(cmd,cwd=scope['project'],capture_output=True)
        assert refused.returncode!=0 and b'Existing run differs' in refused.stderr;config.write_bytes(old)
        path=store/'smoke/42/aug_supcon/validation_predictions.json'
        with path.open('ab') as f:f.write(b' ')
        refused=subprocess.run(cmd,cwd=scope['project'],capture_output=True)
        assert refused.returncode!=0 and b'Completed artifact changed' in refused.stderr
        report=dict(status='passed',scope='Packaged CPU smoke, real tiny train/validation only; not research scores',
            runs=9,train_rows=8,validation_rows=16,epochs=2,updates_per_run=4,training_views_per_run=32,
            matched_initialization=True,different_seed_initialization=True,matched_B_C_augmentation=True,
            full_cpu_training_blocked=True,smoke_rejected_as_full=True,completed_reuse=True,
            source_configuration_tamper_rejected=True,damaged_prediction_rejected=True,
            nested_export_and_download_audit=True,eight_CPU_replays_per_run=True,
            artifacts=scope['expected'],notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    runner.save_json_atomic(dest/'verification.json',report)
    print('Nine packaged visual A/B/C real-input smoke runs passed.',flush=True)


if __name__=='__main__':main()
