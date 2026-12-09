"""Audit returned pilot evidence; only eight original-input CPU replays/model."""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import summarize_low_engagement as verifier
from cmose_low_engagement import probabilities
runner=verifier.runner
pilot=runner.pilot


def extract_exact(source,destination):
    expected=verifier.archive_members()
    with zipfile.ZipFile(source) as z:
        if len(z.namelist())!=len(expected) or set(z.namelist())!=expected or z.testzip() is not None:
            raise ValueError('Archive inventory/CRC differs')
        z.extractall(destination)


def audit(source,dest,smoke=False):
    dest.mkdir(parents=True,exist_ok=True);sha=pilot.sha256(source);archived=dest/source.name
    if archived.exists() and pilot.sha256(archived)!=sha:raise ValueError('Different archive already stored')
    checks={};torch.set_num_threads(1)
    cache,ac6,scaler,_,val,_=pilot.load_inputs();selected=pilot.smoke_rows(val,1)
    def batch(rows):return pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);extract_exact(source,work)
        before={n:(work/n).read_bytes() for n in verifier.OUTPUTS}
        comparison=verifier.summarize(work,smoke)
        for n,b in before.items():
            if (work/n).read_bytes()!=b:raise ValueError('Recomputed analysis/fusion differs: '+n)
        for name in runner.MODELS:
            for h,records in zip(pilot.read_json(work/name/'history.json'),pilot.read_json(work/name/'predictions_by_epoch.json')):
                y=np.array([r['target'] for r in records]);p=np.array([r['prediction'] for r in records]);probs=np.array([probabilities(r)[:2].sum() for r in records]);s=h['metrics']['overall']
                if abs(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0)-s['four_class']['macro_f1'])>1e-12:raise ValueError('sklearn four-class F1 differs')
                if confusion_matrix(y,p,labels=[0,1,2,3]).tolist()!=s['four_class']['confusion_matrix_true_rows']:raise ValueError('sklearn four-class confusion differs')
                if abs(average_precision_score(y<2,probs)-s['low']['ap'])>1e-12 or abs(f1_score(y<2,probs>=.5,zero_division=0)-s['low']['f1'])>1e-12:raise ValueError('sklearn low AP/F1 differs')
            ckpt=torch.load(work/name/'best.pt',map_location='cpu',weights_only=True)
            model=runner.make_model(42,name);model.load_state_dict(ckpt['model'],strict=True)
            replay,_=runner.evaluate(model,selected,batch,8)
            byid={r['sample_id']:r for r in pilot.read_json(work/name/'validation_predictions.json')};delta=0.
            for r in replay:
                ref=byid[r['sample_id']]
                if any(r[k]!=ref[k] for k in ('target','prediction','mask')):raise ValueError('CPU replay classes differ')
                delta=max(delta,max(abs(a-b) for a,b in zip(r['logits'],ref['logits'])))
                if not np.allclose(r['logits'],ref['logits'],rtol=1e-4,atol=1e-4):raise ValueError('CPU replay logits differ')
            checks[name]=dict(replayed_rows=8,max_logit_difference=delta)
            out=dest/name;out.mkdir(exist_ok=True)
            for n in ('validation.json','history.json'):runner.save_json_atomic(out/n,pilot.read_json(work/name/n))
        for n in verifier.OUTPUTS:shutil.copyfile(work/n,dest/n)
        if not archived.exists():
            shutil.copyfile(source,work/'verified.zip')
            if pilot.sha256(work/'verified.zip')!=sha:raise ValueError('Source archive changed')
            (work/'verified.zip').replace(archived)
    result=dict(status='passed',smoke=smoke,archive_sha256=sha,archive_members=len(verifier.archive_members()),checks=checks,
        all_epochs_metrics_CE_and_AP_selection_verified=True,fixed_budgets_and_optimizer_verified=True,
        shared_initial_components_verified=True,fixed_probability_average_verified=True,
        sklearn_metrics_verified=True,scope='Eight validation rows/model CPU replay; no full local training or full prediction replay.',
        initialization_scope='Shared component hashes always checked; byte reconstruction only when Torch versions match.')
    runner.save_json_atomic(dest/'verification.json',result)
    print('Three low-engagement models and fixed fusion audited; smoke='+str(smoke),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--destination',type=Path,default=ROOT/'results/colab_low_engagement_pilot_v1')
    a=p.parse_args();audit(a.source,a.destination)
