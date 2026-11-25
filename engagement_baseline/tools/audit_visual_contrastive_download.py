"""Audit the returned nine-run archive; only eight CPU validation replays/run."""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, f1_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import summarize_visual_contrastive as verifier
from tools.summarize_visual_contrastive_results import aggregate
runner=verifier.runner
pilot=runner.pilot


def extract_exact(source,destination,expected):
    with zipfile.ZipFile(source) as z:
        if len(z.namelist())!=len(expected) or set(z.namelist())!=expected or z.testzip() is not None:
            raise ValueError('Archive inventory/CRC differs')
        # All allowed names are explicit safe names (no user-provided relative paths).
        z.extractall(destination)


def audit(source,dest,smoke=False):
    dest.mkdir(parents=True,exist_ok=True)
    sha=pilot.sha256(source); archived=dest/source.name
    if archived.exists() and pilot.sha256(archived)!=sha:raise ValueError('Different archive already stored')
    checks={};torch.set_num_threads(1)
    cache,ac6,scaler,_,val,_=pilot.load_inputs();selected=pilot.smoke_rows(val,1)
    def batch(rows):return pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp)
        extract_exact(source,work,{f'seed{s}.zip' for s in (42,43,44)})
        for seed in (42,43,44):
            folder=work/str(seed);folder.mkdir()
            expected={'comparison.json'}|{f'{m}/{n}' for m in runner.MODES for n in (*runner.ARTIFACTS,'validation.json')}
            extract_exact(work/f'seed{seed}.zip',folder,expected)
            actual=verifier.verify(folder,seed,smoke)
            if actual!=pilot.read_json(folder/'comparison.json'):raise ValueError('Recomputed comparison differs')
            modes={}
            for mode in runner.MODES:
                history=pilot.read_json(folder/mode/'history.json');epochs=pilot.read_json(folder/mode/'predictions_by_epoch.json')
                for row,pred in zip(history,epochs):
                    y=[r['target'] for r in pred];p=[r['prediction'] for r in pred];metric=row['metrics']['overall']
                    if abs(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0)-metric['macro_f1'])>1e-12:
                        raise ValueError('sklearn F1 differs')
                    if confusion_matrix(y,p,labels=[0,1,2,3]).tolist()!=metric['confusion_matrix_true_rows']:
                        raise ValueError('sklearn confusion matrix differs')
                model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
                ckpt=torch.load(folder/mode/'best.pt',map_location='cpu',weights_only=True)
                model.load_state_dict(ckpt['model'],strict=True)
                replay,_=runner.evaluate(model,selected,batch,8)
                by_id={r['sample_id']:r for r in pilot.read_json(folder/mode/'validation_predictions.json')}
                delta=0.
                for record in replay:
                    ref=by_id[record['sample_id']]
                    if any(record[k]!=ref[k] for k in ('target','prediction','mask')):raise ValueError('CPU replay classes differ')
                    delta=max(delta,max(abs(a-b) for a,b in zip(record['logits'],ref['logits'])))
                    if not torch.allclose(torch.tensor(record['logits']),torch.tensor(ref['logits']),rtol=1e-4,atol=1e-4):
                        raise ValueError('CPU replay logits differ')
                modes[mode]=dict(replayed_rows=8,max_logit_difference=delta)
                out=dest/str(seed)/mode;out.mkdir(parents=True,exist_ok=True)
                for name in ('validation.json','history.json'):runner.save_json_atomic(out/name,pilot.read_json(folder/mode/name))
            runner.save_json_atomic(dest/str(seed)/'comparison.json',actual)
            checks[str(seed)]=dict(inner_sha256=pilot.sha256(work/f'seed{seed}.zip'),members=len(expected),modes=modes)
        if not archived.exists():
            shutil.copyfile(source,work/'verified.zip')
            if pilot.sha256(work/'verified.zip')!=sha:raise ValueError('Archive changed during verification')
            (work/'verified.zip').replace(archived)
    result=dict(status='passed',smoke=smoke,archive_sha256=sha,checks=checks,
                all_epochs_verified=True,fixed_budgets_verified=True,matching_verified=True,
                sklearn_metrics_verified=True,original_validation_raw_logits_verified=True,
                replay_scope='Eight validation rows per run on CPU; no full training or full prediction replay.',
                initialization_scope='Paired initial hashes always verified; exact reconstruction only when Torch versions match.')
    runner.save_json_atomic(dest/'verification.json',result);aggregate(dest,smoke)
    print('Nine visual A/B/C runs audited; smoke='+str(smoke),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--destination',type=Path,default=ROOT/'results/colab_visual_contrastive_comparison_v1')
    args=p.parse_args();audit(args.source,args.destination)
