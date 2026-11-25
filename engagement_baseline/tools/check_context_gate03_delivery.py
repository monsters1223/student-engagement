"""Exercise packaged nine-run smoke with explicit synthetic frozen references.

The true full checkpoints live in the user's Drive. Fixtures are confined to a
temporary project, are labelled smoke_fixture, and are rejected for full training.
"""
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
runner=importlib.import_module('34_train_context_gate03')


def main():
    dest=ROOT/'results/context_gate03_delivery_v1';dest.mkdir(exist_ok=True)
    colab=ROOT/'colab';nb=colab/'cmose_context_gate03_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    for c in cells:compile(c,nb.name,'exec')
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'results'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',hashlib=hashlib,json=json,
            shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        project=scope['project']
        cache,ac6,scaler,_,val,_=runner.pilot.load_inputs()
        val=runner.pilot.smoke_rows(val,2)
        data=runner.pilot.inputs.cmose_batch(cache,ac6,val,scaler)
        torch.set_num_threads(1)
        refs={};scope['DRIVE']=work/'drive'
        for seed in (42,43,44):
            torch.manual_seed(seed)
            reference=runner.pilot.inputs.CMOSEPilot(runner.pilot.read_json(runner.pilot.inputs.CONFIG)['cmose']['backbone'],'visual').eval()
            with torch.inference_mode():pred=reference(data).argmax(1).tolist()
            rows=[dict(sample_id=r['sample_id'],target=int(r['label_id']),prediction=p) for r,p in zip(val,pred)]
            path=scope['DRIVE']/f'cmose_experiment_results/group_disjoint_visual_seed{seed}_multiepoch_v1/best.pt'
            path.parent.mkdir(parents=True,exist_ok=True)
            sig=dict(seed=seed,mode='visual',purpose='synthetic local smoke fixture')
            runner.save_checkpoint(path,dict(signature=sig,epoch=1,model=reference.state_dict()))
            predpath=project/f'context_gate_inputs/{seed}/validation_predictions.json'
            runner.save_json_atomic(predpath,rows)
            refs[str(seed)]=dict(sha256=runner.pilot.sha256(path),signature=sig,epoch=1,smoke_fixture=True,
                prediction_sha256=runner.pilot.sha256(predpath))
        runner.save_json_atomic(project/'context_gate_inputs/references.json',refs)
        exec(next(c for c in cells if 'REFERENCE_STORE =' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        initial=[]
        for seed in (42,43,44):
            c=runner.pilot.read_json(store/f'smoke/{seed}/comparison.json')
            assert c['train_rows']==8 and c['validation_rows']==16 and len(c['modes'])==1
            hashes=[]
            for mode,r in c['modes'].items():
                assert r['epochs']==2
                report=runner.pilot.read_json(store/f'smoke/{seed}/{mode}/validation.json')
                hashes.append(report['initial_sha256'])
            assert len(set(hashes))==1;initial.append(hashes[0])
            with zipfile.ZipFile(store/f'smoke/seed{seed}.zip') as z:
                assert z.testzip() is None and len(z.namelist())==8
                for n,sha in c['verified_file_sha256'].items():assert hashlib.sha256(z.read(n)).hexdigest()==sha
        assert len(set(initial))==3
        command=[sys.executable,'34_train_context_gate03.py','--seed','42','--mode','third','--device','cpu','--smoke','--output',str(store/'smoke/42')]
        reused=subprocess.run(command,cwd=project,capture_output=True,check=True)
        assert b'Verified completed' in reused.stdout
        path=store/'smoke/42/third/validation_predictions.json'
        with path.open('ab') as f:f.write(b' ')
        refused=subprocess.run(command,cwd=project,capture_output=True)
        assert refused.returncode!=0 and b'Completed artifact changed' in refused.stderr
        fixture_refusal=subprocess.run([sys.executable,'-c',"import importlib; importlib.import_module('34_train_context_gate03').load_reference(42,False)"],cwd=project,capture_output=True)
        assert fixture_refusal.returncode!=0 and b'Synthetic local fixture' in fixture_refusal.stderr
        report=dict(status='passed',scope='packaged CPU smoke only; synthetic frozen references, real tiny inputs',
            runs=3,train_rows=8,validation_rows=16,epochs=2,shared_initialization=True,
            completed_reuse=True,damaged_prediction_rejected=True,synthetic_reference_full_run_rejected=True,
            artifacts=scope['expected'],notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    runner.save_json_atomic(dest/'verification.json',report)
    print('Three packaged smoke runs and export checks passed.',flush=True)


if __name__=='__main__':main()
