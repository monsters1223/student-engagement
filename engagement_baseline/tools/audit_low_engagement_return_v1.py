"""Portable v1 return audit: immutable shipped source pins, derived float atol 1e-12.

The shipped byte-exact auditor remains unchanged because its SHA is in v1 run
signatures. Only derived JSON/CSV floating-point roundoff is tolerated here;
IDs, integer decisions, source hashes and original training evidence stay strict.
"""
import argparse
import csv
import io
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.audit_low_engagement_download import extract_exact, verifier, runner, pilot
from cmose_low_engagement import probabilities

ATOL=1e-12


def compare_derived(name, original, recomputed):
    result=dict(byte_identical=original==recomputed,max_abs_numeric_difference=0.,numeric_values_with_differences=0)
    def fail():raise ValueError('Recomputed derived artifact differs: '+name)
    def number(a,b):
        if not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>ATOL:fail()
        result['max_abs_numeric_difference']=max(result['max_abs_numeric_difference'],abs(a-b))
        result['numeric_values_with_differences']+=int(a!=b)
    def compare(a,b):
        if type(a) is not type(b):fail()
        if isinstance(a,float):number(a,b)
        elif isinstance(a,dict):
            if a.keys()!=b.keys():fail()
            for k in a:compare(a[k],b[k])
        elif isinstance(a,list):
            if len(a)!=len(b):fail()
            for x,y in zip(a,b):compare(x,y)
        elif a!=b:fail()
    if name.endswith('.json'):
        compare(json.loads(original),json.loads(recomputed))
    elif name.endswith('.csv'):
        a=csv.DictReader(io.StringIO(original.decode('utf-8-sig')));b=csv.DictReader(io.StringIO(recomputed.decode('utf-8-sig')))
        if a.fieldnames!=b.fieldnames:fail()
        x,y=list(a),list(b)
        if len(x)!=len(y):fail()
        numeric={'ap','precision','recall','f1','hd_low_recall','hd_four_class_recall','macro_f1'}
        for one,two in zip(x,y):
            for k in a.fieldnames:
                if k.endswith('_p_low') or k in numeric:number(float(one[k]),float(two[k]))
                elif one[k]!=two[k]:fail()
    elif original.decode('utf-8').replace('\r\n','\n')!=recomputed.decode('utf-8').replace('\r\n','\n'):fail()
    return result


def audit(source,dest,smoke=False):
    dest.mkdir(parents=True,exist_ok=True);sha=pilot.sha256(source);archived=dest/source.name
    if archived.exists() and pilot.sha256(archived)!=sha:raise ValueError('Different archive already stored')
    checks={};torch.set_num_threads(1)
    cache,ac6,scaler,_,val,_=pilot.load_inputs();selected=pilot.smoke_rows(val,1)
    def batch(rows):return pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);extract_exact(source,work)
        before={n:(work/n).read_bytes() for n in verifier.OUTPUTS}
        verifier.summarize(work,smoke)  # All 90 epochs/source pins/selection/budgets/optimizer remain strict.
        derived={n:compare_derived(n,b,(work/n).read_bytes()) for n,b in before.items()}
        for n,b in before.items():(work/n).write_bytes(b)  # Archive and exported outputs preserve returned bytes.
        for name in runner.MODELS:
            for h,records in zip(pilot.read_json(work/name/'history.json'),pilot.read_json(work/name/'predictions_by_epoch.json')):
                y=np.array([r['target'] for r in records]);p=np.array([r['prediction'] for r in records]);probs=np.array([probabilities(r)[:2].sum() for r in records]);s=h['metrics']['overall']
                if abs(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0)-s['four_class']['macro_f1'])>ATOL:raise ValueError('sklearn four-class F1 differs')
                if confusion_matrix(y,p,labels=[0,1,2,3]).tolist()!=s['four_class']['confusion_matrix_true_rows']:raise ValueError('sklearn confusion differs')
                if abs(average_precision_score(y<2,probs)-s['low']['ap'])>ATOL or abs(f1_score(y<2,probs>=.5,zero_division=0)-s['low']['f1'])>ATOL:raise ValueError('sklearn low AP/F1 differs')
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
            if pilot.sha256(work/'verified.zip')!=sha:raise ValueError('Archive changed during audit')
            (work/'verified.zip').replace(archived)
    result=dict(status='passed',smoke=smoke,archive_sha256=sha,archive_members=len(verifier.archive_members()),checks=checks,
        all_epochs_metrics_CE_and_AP_selection_verified=True,fixed_budgets_and_optimizer_verified=True,
        shared_initial_components_verified=True,fixed_probability_average_verified=True,sklearn_metrics_verified=True,
        derived_float_atol=ATOL,derived_artifact_comparison=derived,original_returned_bytes_preserved=True,
        original_v1_shipped_source_pins_unchanged=True,auditor_sha256=pilot.sha256(Path(__file__)),
        scope='Eight original validation rows/model CPU replay; no training or test evaluation.',
        initialization_scope='Shared component hashes checked; byte reconstruction only when Torch versions match.')
    runner.save_json_atomic(dest/'verification.json',result)
    print('Portable v1 return audit passed; original evidence unchanged; smoke='+str(smoke),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--destination',type=Path,default=ROOT/'results/colab_low_engagement_pilot_v1')
    a=p.parse_args();audit(a.source,a.destination)
