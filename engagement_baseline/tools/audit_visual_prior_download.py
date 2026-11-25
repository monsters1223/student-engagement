"""Audit all six visual prior runs and replay eight validation rows per run."""
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
import torch
from sklearn.metrics import f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import summarize_visual_prior as verifier
runner=verifier.runner
pilot=runner.pilot


def main(source):
    dest=ROOT/'results/colab_visual_prior_comparison_v1';dest.mkdir(exist_ok=True)
    sha=pilot.sha256(source);archived=dest/source.name
    if archived.exists() and pilot.sha256(archived)!=sha:raise ValueError('Different archive already stored')
    checks={}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp)
        with zipfile.ZipFile(source) as outer:
            if len(outer.namelist())!=3 or set(outer.namelist())!={f'seed{s}.zip' for s in (42,43,44)} or outer.testzip() is not None:
                raise ValueError('Outer inventory/CRC differs')
            outer.extractall(work)
        cache,ac6,scaler,_,val,_=pilot.load_inputs()
        selected=pilot.smoke_rows(val,1)
        def batch(rows):return pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
        torch.set_num_threads(1)
        for seed in (42,43,44):
            folder=work/str(seed);folder.mkdir()
            with zipfile.ZipFile(work/f'seed{seed}.zip') as z:
                expected={'comparison.json'}|{f'{m}/{n}' for m in runner.MODES for n in (*runner.ARTIFACTS,'validation.json')}
                if len(z.namelist())!=15 or set(z.namelist())!=expected or z.testzip() is not None:raise ValueError('Inner inventory/CRC differs')
                z.extractall(folder)
            actual=verifier.verify(folder,seed,False)
            if actual!=pilot.read_json(folder/'comparison.json'):raise ValueError('Recomputed comparison differs')
            modes={}
            for mode in runner.MODES:
                history=pilot.read_json(folder/mode/'history.json')
                epochs=pilot.read_json(folder/mode/'predictions_by_epoch.json')
                for row,pred in zip(history,epochs):
                    y=[r['target'] for r in pred];p=[r['prediction'] for r in pred]
                    metric=row['metrics']['overall']
                    if abs(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0)-metric['macro_f1'])>1e-12:raise ValueError('sklearn F1 differs')
                    if confusion_matrix(y,p,labels=[0,1,2,3]).tolist()!=metric['confusion_matrix_true_rows']:raise ValueError('sklearn matrix differs')
                model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
                checkpoint=torch.load(folder/mode/'best.pt',map_location='cpu',weights_only=True)
                model.load_state_dict(checkpoint['model'],strict=True)
                replay,_=runner.evaluate(model,selected,batch,8)
                by_id={r['sample_id']:r for r in pilot.read_json(folder/mode/'validation_predictions.json')}
                max_delta=0.
                for r in replay:
                    ref=by_id[r['sample_id']]
                    if any(r[k]!=ref[k] for k in ('target','prediction','mask')):raise ValueError('CPU replay classes differ')
                    max_delta=max(max_delta,max(abs(a-b) for a,b in zip(r['logits'],ref['logits'])))
                    if not torch.allclose(torch.tensor(r['logits']),torch.tensor(ref['logits']),rtol=1e-4,atol=1e-4):
                        raise ValueError('CPU replay logits differ')
                modes[mode]=dict(replayed_rows=8,max_logit_difference=max_delta)
                out=dest/str(seed)/mode;out.mkdir(parents=True,exist_ok=True)
                for n in ('validation.json','history.json'):runner.save_json_atomic(out/n,pilot.read_json(folder/mode/n))
            runner.save_json_atomic(dest/str(seed)/'comparison.json',actual)
            checks[str(seed)]=dict(inner_sha256=pilot.sha256(work/f'seed{seed}.zip'),members=15,modes=modes)
        if not archived.exists():
            shutil.copyfile(source,work/'verified.zip')
            if pilot.sha256(work/'verified.zip')!=sha:raise ValueError('Source archive changed')
            (work/'verified.zip').replace(archived)
    runner.save_json_atomic(dest/'verification.json',dict(status='passed',archive_sha256=sha,
        all_epochs_and_metrics_verified=True,raw_logits_and_validation_CE_verified=True,
        selection_and_stopping_verified=True,shared_initialization_verified=True,optimizer_steps_verified=True,
        all_epoch_sklearn_check=True,checks=checks,
        replay_limit='Eight validation rows per run on CPU; no full local training or prediction replay.'))
    print('Six visual CE/LA runs audited and archived.',flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
