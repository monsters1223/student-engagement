"""Execute the delivered CPU smoke for all six visual CE/LA runs."""
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
runner=importlib.import_module('35_train_visual_prior')


def main():
    colab=ROOT/'colab';nb=colab/'cmose_visual_prior_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    for c in cells:compile(c,nb.name,'exec')
    dest=ROOT/'results/visual_prior_delivery_v1';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'results'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',hashlib=hashlib,json=json,
            shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        initial=[]
        for seed in (42,43,44):
            c=runner.pilot.read_json(store/f'smoke/{seed}/comparison.json')
            assert c['train_rows']==8 and c['validation_rows']==16 and set(c['modes'])=={'ce','la'}
            hashes=[]
            for mode,r in c['modes'].items():
                assert r['epochs']==2 and r['optimizer_updates']==4
                report=runner.pilot.read_json(store/f'smoke/{seed}/{mode}/validation.json')
                assert report['signature']['config']['class_counts']==[237,1477,5650,816]
                hashes.append(report['initial_sha256'])
            assert len(set(hashes))==1;initial.append(hashes[0])
            with zipfile.ZipFile(store/f'smoke/seed{seed}.zip') as z:
                assert z.testzip() is None and len(z.namelist())==15
                for n,sha in c['verified_file_sha256'].items():assert hashlib.sha256(z.read(n)).hexdigest()==sha
        assert len(set(initial))==3
        command=[sys.executable,'35_train_visual_prior.py','--seed','42','--mode','la','--device','cpu','--smoke','--output',str(store/'smoke/42')]
        reused=subprocess.run(command,cwd=scope['project'],capture_output=True,check=True)
        assert b'Verified completed' in reused.stdout
        backbone=scope['project']/'configs/baseline_pilot_v1.json'
        previous=backbone.read_bytes()
        changed=json.loads(previous)
        changed['cmose']['backbone']['dropout']=.4
        backbone.write_text(json.dumps(changed))
        mismatch=subprocess.run(command,cwd=scope['project'],capture_output=True)
        assert mismatch.returncode!=0 and b'Existing run differs' in mismatch.stderr
        backbone.write_bytes(previous)
        path=store/'smoke/42/la/validation_predictions.json'
        with path.open('ab') as f:f.write(b' ')
        refused=subprocess.run(command,cwd=scope['project'],capture_output=True)
        assert refused.returncode!=0 and b'Completed artifact changed' in refused.stderr
        report=dict(status='passed',scope='packaged CPU smoke only; real tiny inputs, fresh trainable visual models',
            runs=6,train_rows=8,validation_rows=16,epochs=2,updates_per_run=4,
            shared_initialization=True,different_seed_initialization=True,raw_logits_and_CE_verified=True,
            completed_reuse=True,damaged_prediction_rejected=True,prior_from_full_train=True,
            changed_backbone_configuration_rejected=True,
            artifacts=scope['expected'],notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    runner.save_json_atomic(dest/'verification.json',report)
    print('Six packaged visual CE/LA smoke runs passed.',flush=True)


if __name__=='__main__':main()
