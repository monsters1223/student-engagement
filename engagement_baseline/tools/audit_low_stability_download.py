"""Audit six new runs and all prediction controls; seed42 is immutable reference."""
import argparse
import csv
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.analyze_low_stability import analyze,DATA_OUTPUTS,PLOT_OUTPUTS,pilot,runner
from tools.export_low_stability import MEMBERS
from tools.audit_low_engagement_return_v1 import compare_derived
from cmose_training_io import save_json_atomic


def extract(source,dest,members):
    with zipfile.ZipFile(source) as z:
        if len(z.namelist())!=len(members) or set(z.namelist())!=set(members) or z.testzip() is not None:raise ValueError('Archive inventory/CRC differs')
        z.extractall(dest)


def compare_artifact(name,a,b):
    if not name.endswith('.csv'):return compare_derived(name,a,b)
    def typed(payload):
        reader=csv.DictReader(io.StringIO(payload.decode('utf-8-sig')));rows=list(reader)
        numeric={'ap','f1','precision','recall','hd_low_recall','hd_four_class_recall','macro_f1','threshold','coupled_p_low','average_p_low','valid_frame_fraction'}
        return dict(columns=reader.fieldnames,rows=[{k:float(v) if k in numeric and v!='' else v for k,v in r.items()} for r in rows])
    return compare_derived(name+'.json',json.dumps(typed(a)).encode(),json.dumps(typed(b)).encode())


def audit(source,dest,smoke=False):
    dest.mkdir(parents=True,exist_ok=True);sha=pilot.sha256(source);stored=dest/source.name
    if stored.exists() and pilot.sha256(stored)!=sha:raise ValueError('Different archive already stored')
    torch.set_num_threads(1);checks={}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);extract(source,work,MEMBERS)
        manifest=pilot.read_json(work/'archive_manifest.json')
        if manifest['smoke'] is not smoke:raise ValueError('Smoke/full archive signature differs')
        if set(manifest['files_sha256'])!=MEMBERS-{'archive_manifest.json'}:raise ValueError('Manifest inventory differs')
        for n,h in manifest['files_sha256'].items():
            if pilot.sha256(work/n)!=h:raise ValueError('Archive artifact changed: '+n)
        if manifest['analysis_source_sha256']!={n:pilot.sha256(ROOT/n) for n in runner.CODE}:raise ValueError('Analysis/source fingerprints differ')
        cfg=pilot.read_json(ROOT/runner.CONFIG)
        if pilot.sha256(work/'seed42.zip')!=cfg['reference_sha256']:raise ValueError('Seed42 reference differs')
        expected={'comparison.json'}|{f'{m}/{n}' for m in runner.MODELS for n in (*runner.ARTIFACTS,'validation.json')}
        for seed in (43,44):
            (work/str(seed)).mkdir();extract(work/f'seed{seed}.zip',work/str(seed),expected)
        before={n:(work/n).read_bytes() for n in DATA_OUTPUTS}
        comparison=analyze(work,smoke,False,export_runs=False)
        derived={n:compare_artifact(n,b,(work/n).read_bytes()) for n,b in before.items()}
        for n,b in before.items():(work/n).write_bytes(b)
        cache,ac6,scaler,_,val,_=pilot.load_inputs();selected=pilot.smoke_rows(val,1)
        batch=lambda rows:pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
        for seed in (43,44):
            checks[seed]={}
            for name in runner.MODELS:
                folder=work/str(seed)/name;ckpt=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
                model=runner.make_model(seed,name);model.load_state_dict(ckpt['model'])
                replay,_=runner.engine.evaluate(model,selected,batch,8)
                ref={r['sample_id']:r for r in pilot.read_json(folder/'validation_predictions.json')};delta=0.
                for r in replay:
                    b=ref[r['sample_id']]
                    if any(r[k]!=b[k] for k in ('target','prediction','mask')):raise ValueError('Replay labels/classes differ')
                    if not np.allclose(r['logits'],b['logits'],atol=1e-4,rtol=1e-4):raise ValueError('Replay logits differ')
                    delta=max(delta,max(abs(x-y) for x,y in zip(r['logits'],b['logits'])))
                checks[seed][name]=dict(rows=8,max_logit_difference=delta)
                target=dest/str(seed)/name;target.mkdir(parents=True,exist_ok=True)
                for n in ('history.json','validation.json'):shutil.copyfile(folder/n,target/n)
        for n in (*DATA_OUTPUTS,*PLOT_OUTPUTS,'archive_manifest.json'):shutil.copyfile(work/n,dest/n)
        if not stored.exists():shutil.copyfile(source,work/'verified.zip');(work/'verified.zip').replace(stored)
    result=dict(status='passed',smoke=smoke,archive_sha256=sha,checks=checks,derived_artifact_comparison=derived,
        reference_scope='Seed42 archive SHA pinned to previously verified v1; no retraining or repeated full replay.',
        new_scope='All new run epochs, source/config/order/budget/AP/optimizer/weights verified, 8 original CPU replays per new model.',
        controls_recomputed=True,plot_scope='PR/learning-curve data recomputed; plot bytes checked against archive manifest, no cross-backend raster byte equality claim.',
        original_outputs_preserved=True,stable_candidate=comparison['stable_candidate'])
    save_json_atomic(dest/'verification.json',result);print('Stability archive audited; smoke='+str(smoke),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--destination',type=Path,default=ROOT/'results/colab_low_stability_v1')
    a=p.parse_args();audit(a.source,a.destination)
