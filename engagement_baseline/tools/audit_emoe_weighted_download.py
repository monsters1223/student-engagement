"""Verify both supplementary seeds with all-epoch checks and small CPU replays."""
import json,shutil,sys,tempfile,zipfile,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import audit_emoe_multiepoch_download as audit
from tools import summarize_emoe_weighted as verifier

def main(source):
    dest=ROOT/'results/colab_emoe_weighted_comparison_v1'
    dest.mkdir(exist_ok=True)
    sha=audit.pilot.sha256(source)
    target=dest/source.name
    if target.exists() and audit.pilot.sha256(target)!=sha:raise ValueError('Different archive already stored')
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder=Path(tmp)
        with zipfile.ZipFile(source) as z:
            if len(z.namelist())!=3 or set(z.namelist())!={'seed42.zip','seed43.zip','seed44.zip'} or z.testzip() is not None:raise ValueError('Outer inventory or CRC')
            z.extractall(folder)
        audit.trainer=verifier.trainer
        audit.pilot=verifier.pilot
        audit.summarize=verifier.summarize
        normalizations=[]
        original_verify=verifier.verify_predictions
        for seed in (42,43,44):
            verifier.SEED=seed
            verifier.REFERENCE=ROOT/f'results/colab_group_disjoint_comparison_v1/{seed}/visual'
            audit.pilot.SEED=seed
            references={}
            with zipfile.ZipFile(folder/f'seed{seed}.zip') as z:
                for mode in verifier.trainer.MODES:
                    epochs=json.loads(z.read(mode+'/predictions_by_epoch.json'))
                    history=json.loads(z.read(mode+'/history.json'))
                    for records,row in zip(epochs,history):
                        references[(mode,audit.pilot.json_digest(records))]=row['diagnostics']
            def reconcile(actual,expected,path=''):
                if isinstance(actual,dict):
                    if actual.keys()!=expected.keys():raise ValueError('Diagnostic keys differ')
                    return {k:reconcile(actual[k],expected[k],path+'/'+k) for k in actual}
                if isinstance(actual,list):
                    if len(actual)!=len(expected):raise ValueError('Diagnostic lengths differ')
                    return [reconcile(a,b,path+'/'+str(i)) for i,(a,b) in enumerate(zip(actual,expected))]
                if actual!=expected:
                    if path.split('/')[-1] not in ('mean_entropy_nats','mean_normalized_entropy') or not math.isclose(actual,expected,rel_tol=0,abs_tol=1e-12):
                        raise ValueError('Diagnostic mismatch: '+path)
                    normalizations.append(dict(seed=seed,path=path,recomputed=actual,exported=expected))
                return expected
            def verified_predictions(records,val,mode):
                ordered,diag=original_verify(records,val,mode)
                expected=references[(mode,audit.pilot.json_digest(records))]
                return ordered,reconcile(diag,expected)
            verifier.verify_predictions=verified_predictions
            try:
                audit.main(folder/f'seed{seed}.zip',dest/str(seed))
            finally:
                verifier.verify_predictions=original_verify
        shutil.copyfile(source,folder/'verified.zip')
        if audit.pilot.sha256(folder/'verified.zip')!=sha:raise ValueError('Archive changed')
        if not target.exists():(folder/'verified.zip').replace(target)
    audit.save_json_atomic(dest/'verification.json',dict(status='passed',entropy_absolute_tolerance=1e-12,entropy_normalizations=normalizations,archive_sha256=sha,seeds=[42,43,44],per_seed_checks={str(s):audit.pilot.read_json(dest/str(s)/'verification.json') for s in (42,43,44)}))
if __name__=='__main__':main(Path(sys.argv[1]))
