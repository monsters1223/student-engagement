"""Audit train/validation fit diagnosis and replay tiny subsets, without training."""
import hashlib
import importlib
import io
import json
import math
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
import torch
from sklearn.metrics import f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
diagnosis=importlib.import_module('36_diagnose_visual_fit')
runner=diagnosis.runner
pilot=runner.pilot


def main(source):
    dest=ROOT/'results/colab_visual_fit_diagnosis_v1';dest.mkdir(exist_ok=True)
    sha=pilot.sha256(source);target=dest/source.name
    if target.exists() and pilot.sha256(target)!=sha:raise ValueError('Different diagnosis already stored')
    populations={split:pilot.inputs.rows('cmose_group_disjoint',split) for split in ('train','validation')}
    assert (len(populations['train']),len(populations['validation']))==(8180,1870)
    cache,ac6,scaler,_,_,_=pilot.load_inputs()
    def batch(rows):return pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
    torch.set_num_threads(1)
    replay_checks={}
    with zipfile.ZipFile(source) as z,zipfile.ZipFile(ROOT/'colab/cmose_visual_fit_diagnosis_patch_v1.zip') as patch:
        members={'comparison.json'}|{f'{s}/{m}/predictions.json' for s in (42,43,44) for m in ('ce','la')}
        assert len(z.namelist())==7 and set(z.namelist())==members and z.testzip() is None
        result=json.loads(z.read('comparison.json'))
        manifest=json.loads(patch.read('visual_fit_inputs/manifest.json'))
        assert result['version']=='cmose_visual_fit_diagnosis_v1' and result['smoke'] is False and result['input_manifest']==manifest
        assert set(result['runs'])=={f'{s}/{m}' for s in (42,43,44) for m in ('ce','la')}
        for name,expected in manifest['files'].items():assert hashlib.sha256(patch.read(name)).hexdigest()==expected
        for split,rows in populations.items():assert result[split+'_ids']==[r['sample_id'] for r in rows]
        assert not set(result['train_ids']) & set(result['validation_ids'])
        for name,r in result['runs'].items():
            records=json.loads(z.read(name+'/predictions.json'))
            assert set(records)=={'train','validation'}
            source_folder='visual_fit_inputs/'+name+'/'
            report=json.loads(patch.read(source_folder+'validation.json'))
            assert r['validation_replay_matches'] and r['best_epoch']==report['best_epoch']
            assert r['checkpoint_sha256']==manifest['files'][source_folder+'best.pt']
            for path,expected in report['signature']['sources'].items():assert pilot.sha256(ROOT/path)==expected
            original={x['sample_id']:x for x in json.loads(patch.read(source_folder+'validation_predictions.json'))}
            for split,rows in populations.items():
                pred=records[split]
                assert [x['sample_id'] for x in pred]==[x['sample_id'] for x in rows]
                for x,row in zip(pred,rows):
                    assert x['target']==int(row['label_id']) and type(x['target']) is int
                    assert x['mask']==[True,row['audio_mask']=='True',row['text_mask']=='True'] and x['modality_state']==row['modality_state']
                    assert len(x['logits'])==4 and all(math.isfinite(v) for v in x['logits'])
                    assert type(x['prediction']) is int and x['prediction']==max(range(4),key=lambda c:x['logits'][c])
                    if split=='validation':
                        ref=original[x['sample_id']]
                        assert x['prediction']==ref['prediction']
                        assert torch.allclose(torch.tensor(x['logits']),torch.tensor(ref['logits']),rtol=1e-4,atol=1e-4)
                diag=diagnosis.diagnostics(pred)
                assert diag=={k:v for k,v in r[split].items() if k!='raw_ce'}
                mean=math.fsum(v['n']*v['mean_raw_ce'] for v in diag['class_diagnostics'].values())/len(pred)
                assert math.isclose(mean,r[split]['raw_ce'],rel_tol=3e-6,abs_tol=3e-6)
                y=[x['target'] for x in pred];choices=[x['prediction'] for x in pred]
                assert abs(f1_score(y,choices,labels=[0,1,2,3],average='macro',zero_division=0)-diag['metrics']['overall']['macro_f1'])<1e-12
                assert confusion_matrix(y,choices,labels=[0,1,2,3]).tolist()==diag['metrics']['overall']['confusion_matrix_true_rows']
            state=torch.load(io.BytesIO(patch.read(source_folder+'best.pt')),map_location='cpu',weights_only=True)
            assert state['signature']==report['signature'] and state['epoch']==report['best_epoch']
            model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
            model.load_state_dict(state['model'],strict=True)
            replay_checks[name]={}
            for split,rows in populations.items():
                selected=pilot.smoke_rows(rows,1)
                replay,_=runner.evaluate(model,selected,batch,8)
                lookup={x['sample_id']:x for x in records[split]}
                delta=0.
                for x in replay:
                    ref=lookup[x['sample_id']]
                    assert x['prediction']==ref['prediction'] and x['target']==ref['target']
                    assert torch.allclose(torch.tensor(x['logits']),torch.tensor(ref['logits']),rtol=1e-4,atol=1e-4)
                    delta=max(delta,max(abs(a-b) for a,b in zip(x['logits'],ref['logits'])))
                replay_checks[name][split]=dict(rows=8,max_logit_difference=delta)
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=dest,suffix='.partial',delete=False) as f:temporary=Path(f.name)
            shutil.copyfile(source,temporary)
            assert pilot.sha256(temporary)==sha
            temporary.replace(target)
        (dest/'comparison.json').write_bytes(z.read('comparison.json'))
    runner.save_json_atomic(dest/'verification.json',dict(status='passed',archive_sha256=sha,crc_members=7,
        models=6,train_rows=8180,validation_rows=1870,all_predictions_metrics_margins_CE_verified=True,
        original_validation_replay_matches=True,sklearn_metrics_verified=True,checks=replay_checks,
        limitation='CPU replay eight train and eight validation rows per model; no training or full local replay.'))
    print('Train/validation fit diagnosis verified and archived.',flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
