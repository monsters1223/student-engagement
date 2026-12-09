"""Audit returned frame-order results without a full local prepared-frame cache."""
import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from sklearn.metrics import f1_score,confusion_matrix

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools import summarize_frame_order as verifier
from tools.audit_visual_contrastive_download import extract_exact
from cmose_frame_inputs import verify_source
from cmose_training_io import save_json_atomic
runner=verifier.runner;engine=runner.engine;pilot=runner.pilot


def audit(source,dest,smoke=False):
    dest.mkdir(parents=True,exist_ok=True);sha=pilot.sha256(source)
    stored=dest/source.name
    if stored.exists() and pilot.sha256(stored)!=sha:raise ValueError('Different result archive already stored')
    raw_sources=verify_source();checks={};environment=None
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp);extract_exact(source,work,{f'seed{s}.zip' for s in (42,43,44)})
        for seed in (42,43,44):
            folder=work/str(seed);folder.mkdir()
            expected={'comparison.json','frame_input_metadata.json'}|{f'{v}/{n}' for v in runner.MODES for n in (*engine.ARTIFACTS,'validation.json')}
            extract_exact(work/f'seed{seed}.zip',folder,expected)
            meta=pilot.read_json(folder/'frame_input_metadata.json')
            if any(meta['sources'][n]!=h for n,h in raw_sources.items()):raise ValueError('Original frame provenance differs')
            actual=verifier.verify(folder,seed,smoke)
            if actual!=pilot.read_json(folder/'comparison.json'):raise ValueError('Recomputed frame comparison differs')
            for variant in runner.MODES:
                sig=pilot.read_json(folder/variant/'run.json')
                if environment is None:environment=sig['environment']
                if environment!=sig['environment']:raise ValueError('Environment differs across seeds/variants')
                epochs=pilot.read_json(folder/variant/'predictions_by_epoch.json')
                history=pilot.read_json(folder/variant/'history.json')
                for row,records in zip(history,epochs):
                    y=[r['target'] for r in records];p=[r['prediction'] for r in records]
                    d=row['metrics']['overall']
                    if abs(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0)-d['macro_f1'])>1e-12:
                        raise ValueError('Independent sklearn F1 differs')
                    if confusion_matrix(y,p,labels=[0,1,2,3]).tolist()!=d['confusion_matrix_true_rows']:
                        raise ValueError('Independent confusion matrix differs')
                out=dest/str(seed)/variant;out.mkdir(parents=True,exist_ok=True)
                for name in ('history.json','validation.json','run.json'):save_json_atomic(out/name,pilot.read_json(folder/variant/name))
            save_json_atomic(dest/str(seed)/'comparison.json',actual)
            save_json_atomic(dest/str(seed)/'frame_input_metadata.json',meta)
            checks[str(seed)]=dict(members=len(expected),eight_rows_replayed_per_variant=True)
        if not stored.exists():
            shutil.copyfile(source,work/'verified.zip')
            if pilot.sha256(work/'verified.zip')!=sha:raise ValueError('Archive changed during verification')
            (work/'verified.zip').replace(stored)
    result=dict(status='passed',smoke=smoke,archive_sha256=sha,checks=checks,
        scope='All epochs/metrics/CE/budgets/initial-pair/checkpoints verified; eight raw-source CPU replay rows per model.',
        limitations='Full prepared-frame arrays are not returned; their declared hashes and source/fit identities are checked, not all arrays replayed locally. Initial tensors reconstructed only for matching Torch versions.')
    save_json_atomic(dest/'verification.json',result);verifier.aggregate(dest,smoke)
    print('Nine frame-order runs audited; smoke='+str(smoke),flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path)
    p.add_argument('--destination',type=Path,default=ROOT/'results/colab_frame_order_comparison_v1')
    a=p.parse_args();audit(a.source,a.destination)
