"""Audit returned nine context-strength runs and replay tiny validation subsets."""
import importlib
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
from tools import summarize_context_gate as verifier
runner=verifier.runner
pilot=runner.pilot


def main(source):
    dest=ROOT/'results/colab_context_gate_comparison_v1';dest.mkdir(exist_ok=True)
    sha=pilot.sha256(source);archived=dest/source.name
    if archived.exists() and pilot.sha256(archived)!=sha:raise ValueError('Different archive already stored')
    # The original visual best.pt bytes live only in Drive. Reconstruct the frozen
    # module from the returned full checkpoint, then compare every best/resume
    # reference tensor and all exported reference predictions through the verifier.
    with zipfile.ZipFile(ROOT/'colab/cmose_context_gate_patch_v1.zip') as patch:
        for name in patch.namelist():
            if name.startswith('context_gate_inputs/'):
                p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
                if p.exists() and p.read_bytes()!=patch.read(name):raise ValueError('Local reference metadata differs')
                p.write_bytes(patch.read(name))
    refs=pilot.read_json(ROOT/'context_gate_inputs/references.json')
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
                if len(z.namelist())!=22 or set(z.namelist())!=expected or z.testzip() is not None:raise ValueError('Inner inventory/CRC differs')
                z.extractall(folder)
            full=torch.load(folder/'full/best.pt',map_location='cpu',weights_only=True)
            ref_state={n[len('reference.'):]:w for n,w in full['model'].items() if n.startswith('reference.')}
            def reconstructed_reference(requested_seed,smoke):
                if requested_seed!=seed or smoke:raise ValueError('Unexpected reference request')
                reference=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
                reference.load_state_dict(ref_state,strict=True)
                return reference,refs[str(seed)]
            original_loader=runner.load_reference
            runner.load_reference=reconstructed_reference
            try:actual=verifier.verify(folder,seed,False)
            finally:runner.load_reference=original_loader
            exported=pilot.read_json(folder/'comparison.json')
            if actual!=exported:raise ValueError('Comparison recomputation differs')
            modes={}
            for mode in runner.MODES:
                history=pilot.read_json(folder/mode/'history.json')
                epochs=pilot.read_json(folder/mode/'predictions_by_epoch.json')
                for row,pred in zip(history,epochs):
                    y=[r['target'] for r in pred];p=[r['prediction'] for r in pred]
                    metric=row['metrics']['overall']['fusion']
                    if abs(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0)-metric['macro_f1'])>1e-12:raise ValueError('sklearn F1 differs')
                    if confusion_matrix(y,p,labels=[0,1,2,3]).tolist()!=metric['confusion_matrix_true_rows']:raise ValueError('sklearn matrix differs')
                reference,_=reconstructed_reference(seed,False)
                model=runner.ContextGate(reference,mode)
                checkpoint=torch.load(folder/mode/'best.pt',map_location='cpu',weights_only=True)
                model.load_state_dict(checkpoint['model'],strict=True)
                replay,_=runner.evaluate(model,selected,batch,8)
                by_id={r['sample_id']:r for r in pilot.read_json(folder/mode/'validation_predictions.json')}
                max_difference=0.
                for r in replay:
                    ref=by_id[r['sample_id']]
                    if any(r[k]!=ref[k] for k in ('target','prediction','visual_prediction','mask')):raise ValueError('CPU replay classes differ')
                    max_difference=max(max_difference,abs(r['gate']-ref['gate']))
                if max_difference>1e-5:raise ValueError('CPU gate replay differs')
                modes[mode]=dict(replayed_rows=8,max_gate_difference=max_difference)
                out=dest/str(seed)/mode;out.mkdir(parents=True,exist_ok=True)
                for n in ('validation.json','history.json'):runner.save_json_atomic(out/n,pilot.read_json(folder/mode/n))
            out=dest/str(seed);runner.save_json_atomic(out/'comparison.json',actual)
            checks[str(seed)]=dict(inner_sha256=pilot.sha256(work/f'seed{seed}.zip'),members=22,modes=modes)
        if not archived.exists():
            shutil.copyfile(source,work/'verified.zip')
            if pilot.sha256(work/'verified.zip')!=sha:raise ValueError('Source archive changed')
            (work/'verified.zip').replace(archived)
    runner.save_json_atomic(dest/'verification.json',dict(status='passed_with_limitations',archive_sha256=sha,
        all_epochs_and_metrics_verified=True,selection_and_stopping_verified=True,frozen_reference_consistent=True,
        original_reference_predictions_match=True,shared_initialization_verified=True,all_epoch_sklearn_check=True,
        checks=checks,limitations=['Original visual best.pt bytes were not included; original SHA cannot be independently rehashed.',
            'Frozen reference tensors reconstructed from returned checkpoints; compared across all best/resume states.',
            'CPU replay covers eight validation rows per run; validation loss not independently recomputed from full logits.']))
    print('Nine context-strength runs audited; original reference byte-hash limitation recorded.')


if __name__=='__main__':main(Path(sys.argv[1]))
