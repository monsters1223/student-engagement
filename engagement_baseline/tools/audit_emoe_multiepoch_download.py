"""Audit a returned multi-epoch archive and replay tiny validation subsets."""
import importlib,json,shutil,sys,tempfile,zipfile
from pathlib import Path
import torch
from sklearn.metrics import f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.summarize_emoe_multiepoch import summarize,trainer
from cmose_training_io import save_json_atomic
from cmose_emoe import CMOSEEMOE
pilot=trainer.pilot

def main(source, destination=None):
    dest=destination or ROOT/'results/colab_emoe_multiepoch_comparison_v1'
    dest.mkdir(parents=True,exist_ok=True)
    sha=pilot.sha256(source)
    original=dest/source.name
    if original.exists() and pilot.sha256(original)!=sha:
        raise ValueError('Different archive already stored')
    members={f'{m}/{n}' for m in trainer.MODES for n in (*trainer.ARTIFACTS,'validation.json')}
    members.update(['comparison.json','historical_visual/validation.json','historical_visual/validation_predictions.json'])
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder=Path(tmp)
        with zipfile.ZipFile(source) as z:
            if len(z.namelist())!=len(members) or set(z.namelist())!=members or z.testzip() is not None:
                raise ValueError('Inventory/CRC differs')
            expected=json.loads(z.read('comparison.json'))
            for name,digest in expected['verified_file_sha256'].items():
                import hashlib
                if hashlib.sha256(z.read(name)).hexdigest()!=digest: raise ValueError(name)
            z.extractall(folder)
        actual=summarize(folder)
        if actual!=expected: raise ValueError('Comparison differs')
        cache,ac6,scaler,_,val,_=pilot.load_inputs()
        selected=pilot.smoke_rows(val,1)
        def batch(rows): return pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
        pilot.configure(torch.device('cpu'))
        model=CMOSEEMOE()
        initial=pilot.model_digest(model)
        checks={}
        for mode in trainer.MODES:
            report=pilot.read_json(folder/mode/'validation.json')
            epochs=pilot.read_json(folder/mode/'predictions_by_epoch.json')
            for i,records in enumerate(epochs):
                y=[r['target'] for r in records]; pred=[r['prediction'] for r in records]
                metrics=pilot.read_json(folder/mode/'history.json')[i]['diagnostics']['overall']
                if abs(f1_score(y,pred,labels=[0,1,2,3],average='macro',zero_division=0)-metrics['macro_f1'])>1e-12: raise ValueError('sklearn F1')
                if confusion_matrix(y,pred,labels=[0,1,2,3]).tolist()!=metrics['confusion_matrix_true_rows']: raise ValueError('sklearn matrix')
            state=torch.load(folder/mode/'best.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(state['model'],strict=True)
            replay,_=pilot.evaluate(model,batch,selected,8,mode)
            by_id={r['sample_id']:r for r in pilot.read_json(folder/mode/'validation_predictions.json')}
            delta=0.
            for r in replay:
                ref=by_id[r['sample_id']]
                for k in ('target','prediction','expert_predictions','mask'):
                    if r[k]!=ref[k]: raise ValueError(f'{mode}: replay differs {k}')
                delta=max(delta,max(abs(a-b) for a,b in zip(r['weights'],ref['weights'])))
            if delta>1e-5: raise ValueError('Routing replay differs')
            checks[mode]=dict(replayed_rows=8,max_weight_difference=delta,local_initialization_matches=initial==report['initial_state_sha256'])
        if not original.exists():
            shutil.copyfile(source,folder/'verified.zip')
            if pilot.sha256(folder/'verified.zip')!=sha: raise ValueError('Archive changed')
            (folder/'verified.zip').replace(original)
        save_json_atomic(dest/'comparison.json',actual)
        for mode in trainer.MODES:
            (dest/mode).mkdir(exist_ok=True)
            for name in ('validation.json','history.json'):
                save_json_atomic(dest/mode/name,pilot.read_json(folder/mode/name))
        save_json_atomic(dest/'verification.json',dict(status='passed',archive_sha256=sha,members_crc_checked=len(members),all_epochs_and_selection_verified=True,all_epoch_overall_sklearn_verified=True,comparison_matches_colab=True,checks=checks,local_torch=str(torch.__version__)))
        print(json.dumps(pilot.read_json(dest/'verification.json'),indent=2))
if __name__=='__main__': main(Path(sys.argv[1]))
