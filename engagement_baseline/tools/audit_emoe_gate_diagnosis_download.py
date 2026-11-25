"""Audit fixed-checkpoint masking predictions and independently replay eight rows."""
import hashlib,json,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.summarize_emoe_pilot import verify_predictions,paired_comparison
from data_protocol import classification_metrics
import importlib
pilot=importlib.import_module('27_train_cmose_emoe_pilot')
def main(source):
    dest=ROOT/'results/colab_emoe_gate_diagnosis_v1';dest.mkdir(exist_ok=True)
    sha=pilot.sha256(source);target=dest/source.name
    if target.exists() and pilot.sha256(target)!=sha:raise ValueError('Different diagnosis already stored')
    val=[r for r in pilot.inputs.rows('cmose_group_disjoint','validation') if r['audio_mask']==r['text_mask']=='True']
    members={'comparison.json'}|{f'{s}/{m}/predictions.json' for s in (42,43,44) for m in ('routed',)}
    with zipfile.ZipFile(source) as z,zipfile.ZipFile(ROOT/'colab/cmose_emoe_gate_diagnosis_patch_v1.zip') as patch:
        if len(z.namelist())!=4 or set(z.namelist())!=members or z.testzip() is not None:raise ValueError('Inventory or CRC')
        result=json.loads(z.read('comparison.json'))
        manifest=json.loads(patch.read('diagnosis_inputs/manifest.json'))
        assert result['input_manifest']==manifest and result['smoke'] is False
        assert result['version']=='emoe_gate_diagnosis_v1' and result['selected_ids']==[r['sample_id'] for r in val]
        assert set(result['runs'])=={f'{s}/{m}' for s in (42,43,44) for m in ('routed',)}
        for name,expected in result['sources'].items():assert pilot.sha256(ROOT/name)==expected
        for name,digest in manifest['files'].items():assert hashlib.sha256(patch.read(name)).hexdigest()==digest
        for run,report in result['runs'].items():
            pred=json.loads(z.read(run+'/predictions.json'));mode=run.split('/')[1]
            assert set(pred)=={'VAT','VAT_uniform','V'}
            old=json.loads(patch.read('diagnosis_inputs/'+run+'/validation.json'))
            assert report['best_epoch']==old['best_epoch'] and report['full_replay_matches'] is True
            assert report['checkpoint_sha256']==manifest['files']['diagnosis_inputs/'+run+'/best.pt']
            ref={r['sample_id']:r for r in json.loads(patch.read('diagnosis_inputs/'+run+'/validation_predictions.json'))}
            visual=[dict(r,prediction=r['expert_predictions'][0]) for r in pred['VAT']]
            for a,b in zip(pred['VAT'],pred['VAT_uniform']):
                assert a['expert_predictions']==b['expert_predictions']
                assert all(abs(w-1/3)<1e-6 for w in b['weights'])
            for cond,rows in pred.items():
                expected_rows=[dict(r,audio_mask=str(cond in ('VAT','VAT_uniform')),text_mask=str(cond in ('VAT','VAT_uniform'))) for r in val]
                ordered,_=verify_predictions(rows,expected_rows,mode)
                assert ordered==rows
                metrics=classification_metrics([r['target'] for r in rows],[r['prediction'] for r in rows])
                expert=classification_metrics([r['target'] for r in rows],[r['expert_predictions'][0] for r in rows])
                assert metrics==report['metrics'][cond]['fusion'] and expert==report['metrics'][cond]['visual_expert']
                assert [r['expert_predictions'][0] for r in rows]==[r['expert_predictions'][0] for r in pred['VAT']]
                assert report['comparisons'][cond]==dict(vs_full=paired_comparison(rows,pred['VAT']),vs_visual_expert=paired_comparison(rows,visual))
                if cond=='VAT':
                    for r in rows:
                        assert all(r[k]==ref[r['sample_id']][k] for k in ('target','prediction','mask','expert_predictions'))
                        assert max(abs(a-b) for a,b in zip(r['weights'],ref[r['sample_id']]['weights']))<=1e-5
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            work=Path(tmp)
            with zipfile.ZipFile(ROOT/'colab/cmose_colab_bundle_v1.zip') as base:base.extractall(work)
            project=work/'cmose_colab';patch.extractall(project)
            subprocess.run([sys.executable,'32_diagnose_emoe_gate.py','--device','cpu','--smoke','--output',str(work/'smoke'),'--archive',str(work/'smoke.zip')],cwd=project,check=True)
            for run in result['runs']:
                cpu=pilot.read_json(work/'smoke'/run/'predictions.json')
                exported=json.loads(z.read(run+'/predictions.json'))
                for cond,rows in cpu.items():
                    by_id={r['sample_id']:r for r in exported[cond]}
                    for r in rows:
                        ref=by_id[r['sample_id']]
                        assert all(r[k]==ref[k] for k in ('target','prediction','mask','expert_predictions'))
                        assert max(abs(a-b) for a,b in zip(r['weights'],ref['weights']))<=1e-5
            if not target.exists():
                shutil.copyfile(source,work/'verified.zip')
                assert pilot.sha256(work/'verified.zip')==sha
                (work/'verified.zip').replace(target)
        for name in members:
            p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
    pilot.save_json(dest/'verification.json',dict(status='passed',archive_sha256=sha,crc_members=4,validation_rows=424,runs=3,conditions=3,metrics_and_pairs_recomputed=True,original_VAT_predictions_match=True,visual_expert_invariant=True,cpu_replay_rows_per_condition=8))
    print('All gate diagnosis checks passed.')
if __name__=='__main__':main(Path(sys.argv[1]))
