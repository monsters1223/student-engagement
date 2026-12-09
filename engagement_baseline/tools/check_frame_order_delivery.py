"""Exercise the actual notebook extraction/preparation/nine tiny training runs."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.audit_frame_order_download import audit
from cmose_training_io import save_json_atomic


def main():
    colab=ROOT/'colab';nb=colab/'cmose_frame_order_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    for code in cells:compile(code,nb.name,'exec')
    dest=ROOT/'results/frame_order_delivery_v1';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'store'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',hashlib=hashlib,json=json,
            shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'source_name=' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        try:scope['run_stage']('training')
        except RuntimeError as e:assert 'GPU' in str(e)
        else:raise AssertionError('Full CPU preparation/training allowed')
        prepared=store/'inputs/smoke';meta=json.loads((prepared/'metadata.json').read_text(encoding='utf-8'))
        assert meta['fit_samples']==8 and len(meta['rows'])==24
        assert {r['split'] for r in meta['rows']}=={'train','validation'}
        frames=np.load(prepared/'frames.npy');mask=np.load(prepared/'mask.npy')
        valid=frames[:8].transpose(0,2,1)[mask[:8]].astype(np.float64)
        np.testing.assert_allclose(meta['mean'],valid.mean(0),rtol=1e-12,atol=1e-12)
        sd=valid.std(0);sd[sd==0]=1
        np.testing.assert_allclose(meta['scale'],sd,rtol=1e-12,atol=1e-12)
        for seed in (42,43,44):
            comparison=json.loads((store/f'smoke/{seed}/comparison.json').read_text())
            assert comparison['train_rows']==8 and comparison['validation_rows']==16
            reports={v:json.loads((store/f'smoke/{seed}/{v}/validation.json').read_text()) for v in comparison['variants']}
            assert reports['ordered']['initial_sha256']==reports['within_shuffle']['initial_sha256']
            assert len({r['signature']['common_initial_sha256'] for r in reports.values()})==1
            for r in reports.values():assert r['epochs']==2 and r['optimizer_updates']==4 and r['training_views']==32
        archive=work/'cmose_frame_order_comparison_v1.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
            for seed in (42,43,44):z.write(store/f'smoke/seed{seed}.zip',f'seed{seed}.zip')
        audit(archive,work/'audit',smoke=True)
        try:audit(archive,work/'refuse_smoke',smoke=False)
        except ValueError:pass
        else:raise AssertionError('Smoke accepted as full results')
        cmd=[sys.executable,'39_train_frame_order.py','--seed','42','--variant','ordered','--device','cpu','--smoke',
             '--output',str(store/'smoke/42'),'--inputs',str(prepared)]
        reused=subprocess.run(cmd,cwd=scope['project'],capture_output=True,check=True)
        assert b'Verified completed' in reused.stdout
        cfg=scope['project']/'configs/cmose_frame_order_v1.json';old=cfg.read_bytes();changed=json.loads(old)
        changed['max_epochs']=31;cfg.write_text(json.dumps(changed))
        refused=subprocess.run(cmd,cwd=scope['project'],capture_output=True)
        assert refused.returncode!=0 and b'Existing run differs' in refused.stderr;cfg.write_bytes(old)
        damaged=store/'smoke/42/ordered/validation_predictions.json'
        with damaged.open('ab') as f:f.write(b' ')
        refused=subprocess.run(cmd,cwd=scope['project'],capture_output=True)
        assert refused.returncode!=0 and b'artifact changed' in refused.stderr
        # Cache tensor tamper is rejected before prediction/training.
        payload=prepared/'mask.npy'
        with payload.open('ab') as f:f.write(b' ')
        refused=subprocess.run(cmd,cwd=scope['project'],capture_output=True)
        assert refused.returncode!=0 and b'Prepared frame payload differs' in refused.stderr
        report=dict(status='passed',scope='Packaged CPU tiny smoke only; no full local preparation/training/test',
            runs=9,train_rows=8,validation_rows=16,epochs=2,updates_per_run=4,views_per_run=32,
            train_only_scaler_recomputed=True,ordered_shuffle_same_initialization=True,shared_common_weights=True,
            nine_models_eight_rows_CPU_replay=True,cache_and_prediction_tamper_rejected=True,configuration_change_rejected=True,
            completed_reuse=True,full_CPU_preparation_training_rejected=True,smoke_as_full_rejected=True,
            artifacts=dict(scope['expected'],**{scope['source_name']:scope['source_hash']}),notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    save_json_atomic(dest/'verification.json',report);print('Nine packaged frame-order smoke runs passed.',flush=True)

if __name__=='__main__':main()
