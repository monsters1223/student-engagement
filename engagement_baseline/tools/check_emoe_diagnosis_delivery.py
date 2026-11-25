"""Execute delivered notebook setup and eight-row inference on six checkpoints."""
import hashlib,json,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    colab=ROOT/'colab';nb=colab/'cmose_emoe_diagnosis_v1.ipynb'
    cells=[''.join(c['source']) for c in json.loads(nb.read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    for c in cells:compile(c,nb.name,'exec')
    dest=ROOT/'results/emoe_diagnosis_delivery_v1';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);store=work/'results'
        scope=dict(Path=Path,DRIVE=colab,WORK=work,STORE=store,DEVICE='cpu',hashlib=hashlib,json=json,shutil=shutil,subprocess=subprocess,sys=sys,tempfile=tempfile,zipfile=zipfile)
        exec(next(c for c in cells if 'archive.extractall' in c),scope)
        exec(next(c for c in cells if 'def run_stage(' in c),scope)
        with zipfile.ZipFile(store/'smoke.zip') as z:
            assert z.testzip() is None and len(z.namelist())==7
            r=json.loads(z.read('comparison.json'))
            assert len(r['runs'])==6 and len(r['selected_ids'])==8
            for name,run in r['runs'].items():
                assert run['full_replay_matches'] and set(run['metrics'])=={'VAT','V','VA','VT'}
                preds=json.loads(z.read(name+'/predictions.json'))
                for cond,rows in preds.items():
                    assert [x['sample_id'] for x in rows]==r['selected_ids']
                    for row in rows:
                        expected={'VAT':[True,True,True],'V':[True,False,False],'VA':[True,True,False],'VT':[True,False,True]}[cond]
                        assert row['mask']==expected
                        assert all(w==0 for w,valid in zip(row['weights'],expected) if not valid)
        p=scope['project']/'diagnosis_inputs/42/uniform/best.pt'
        with p.open('ab') as f:f.write(b' ')
        rejected=subprocess.run([sys.executable,'31_diagnose_emoe_masking.py','--device','cpu','--smoke','--output',str(store/'broken'),'--archive',str(store/'broken.zip')],cwd=scope['project'],capture_output=True)
        assert rejected.returncode!=0 and b'Packaged source/checkpoint changed' in rejected.stderr
        report=dict(status='passed',scope='CPU inference eight VAT rows only',checkpoints=6,conditions=4,full_replay_matches=True,visual_expert_invariant=True,mask_checked=True,damaged_checkpoint_rejected=True,artifacts=scope['expected'],notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
    (dest/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Packaged diagnosis checks passed')
if __name__=='__main__':main()
