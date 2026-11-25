"""Check actual notebook setup and all four tiny seed/mode runs on CPU."""
import hashlib,json,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    colab=ROOT/'colab'; nb=colab/'cmose_emoe_weighted_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    for c in cells: compile(c,nb.name,'exec')
    dest=ROOT/'results/emoe_weighted_delivery_v1';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'results'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',hashlib=hashlib,json=json,shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        initial={}
        for seed in (42,43,44):
            folder=store/'smoke'/str(seed)
            c=json.loads((folder/'comparison.json').read_text())
            assert c['seed']==seed and c['training_rows']==8 and c['validation_rows']==16
            assert set(c['modes'])=={'uniform','routed'}
            hashes=[]
            for mode in c['modes']:
                r=json.loads((folder/mode/'validation.json').read_text())
                assert r['epochs']==2 and r['updates']==4 and r['signature']['config']['seed']==seed
                hashes.append(r['initial_state_sha256'])
            assert hashes[0]==hashes[1];initial[seed]=hashes[0]
            assert r['signature']['config']['class_counts']==[237,1477,5650,816]
            with zipfile.ZipFile(store/'smoke'/f'seed{seed}.zip') as z:
                assert len(z.namelist())==17 and z.testzip() is None
                for name,sha in c['verified_file_sha256'].items(): assert hashlib.sha256(z.read(name)).hexdigest()==sha
        assert len(set(initial.values()))==3
        command=[sys.executable,'30_train_cmose_emoe_weighted.py','--seed','43','--mode','uniform','--device','cpu','--smoke','--output',str(store/'smoke/43')]
        reused=subprocess.run(command,cwd=scope['project'],capture_output=True,check=True)
        assert b'Verified completed uniform' in reused.stdout
        path=store/'smoke/43/uniform/validation_predictions.json'
        with path.open('ab') as f:f.write(b' ')
        refused=subprocess.run(command,cwd=scope['project'],capture_output=True)
        assert refused.returncode!=0 and b'Completed artifact changed' in refused.stderr
        report=dict(status='passed',stage='CPU smoke only',seeds=[42,43,44],modes=['uniform','routed'],train_rows=8,validation_rows=16,epochs=2,updates=4,initialization_shared_within_seed=True,initialization_differs_between_seeds=True,completed_reuse=True,damaged_file_rejected=True,artifacts=scope['expected'],notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    (dest/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Packaged multiseed delivery passed')
if __name__=='__main__':main()
