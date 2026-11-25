"""Exercise delivered six-model train/validation inference on tiny real subsets."""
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
runner=importlib.import_module('36_diagnose_visual_fit')


def main():
    colab=ROOT/'colab';nb=colab/'cmose_visual_fit_diagnosis_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    for c in cells:compile(c,nb.name,'exec')
    dest=ROOT/'results/visual_fit_diagnosis_delivery_v1';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'results'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',hashlib=hashlib,json=json,
            shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        with zipfile.ZipFile(store/'visual_fit_smoke.zip') as z:
            assert z.testzip() is None and len(z.namelist())==7
            result=json.loads(z.read('comparison.json'))
            assert result['smoke'] and len(result['runs'])==6
            assert len(result['train_ids'])==len(result['validation_ids'])==8
            assert not (set(result['train_ids']) & set(result['validation_ids']))
            for name,r in result['runs'].items():
                assert r['validation_replay_matches']
                pred=json.loads(z.read(name+'/predictions.json'))
                for split in ('train','validation'):
                    assert [r['sample_id'] for r in pred[split]]==result[split+'_ids']
                    assert runner.diagnostics(pred[split])=={k:v for k,v in r[split].items() if k!='raw_ce'}
        path=scope['project']/'visual_fit_inputs/42/ce/best.pt'
        with path.open('ab') as f:f.write(b' ')
        refused=subprocess.run([sys.executable,'36_diagnose_visual_fit.py','--device','cpu','--smoke',
            '--output',str(store/'broken'),'--archive',str(store/'broken.zip')],cwd=scope['project'],capture_output=True)
        assert refused.returncode!=0 and b'Packaged model/source changed' in refused.stderr
        report=dict(status='passed',scope='six existing models, eight train and eight validation rows each; no training',
            checkpoints=6,train_rows=8,validation_rows=8,diagnostics_recomputed=True,validation_replay_matches=True,
            damaged_checkpoint_rejected=True,artifacts=scope['expected'],notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    runner.save_json_atomic(dest/'verification.json',report)
    print('Six-model train/validation inference delivery passed.',flush=True)


if __name__=='__main__':main()
