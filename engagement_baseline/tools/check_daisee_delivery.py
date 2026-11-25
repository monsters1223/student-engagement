"""Local small synthetic end-to-end delivery check; no GPU or weights download."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from daisee_visual import sha256, atomic_json, manifest_rows, smoke_rows, feature_identity, save_feature


def main():
    check_root=ROOT/'results/daisee_local_checks'
    check_root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=check_root) as tmp:
        temp=Path(tmp)
        with zipfile.ZipFile(ROOT/'colab/daisee_visual_bundle_v1.zip') as z:z.extractall(temp)
        work=temp/'daisee_colab'
        manifest=json.loads((work/'bundle_manifest.json').read_text())
        for n,h in manifest['files'].items():assert sha256(work/n)==h,n
        cache=temp/'synthetic_features';cache.mkdir()
        identity={'smoke':True,'config_sha256':sha256(work/'configs/daisee_visual_v1.json'),
                  'manifest_sha256':sha256(work/'data/protocols/data_evaluation_protocol_v1/daisee_main.csv'),
                  'protocol_sha256':sha256(work/'data/protocols/data_evaluation_protocol_v1/frozen.json'),
                  'weights_url':'https://download.pytorch.org/models/resnet18-f37072fd.pth',
                  'weights_sha256':'f37072fd'+'0'*56,
                  'implementation':{n:sha256(work/n) for n in ['daisee_visual.py','24_prepare_daisee_features.py']},
                  'note':'SYNTHETIC ONLY; not extracted from videos'}
        atomic_json(cache/'identity.json',identity);atomic_json(cache/'complete.json',{'total':24,'synthetic':True})
        rng=np.random.default_rng(91)
        for split,count in [('train',8),('validation',16)]:
            for row in smoke_rows(manifest_rows(split),count):
                save_feature(cache/split/(row['sample_id']+'.npz'),
                             rng.normal(size=(32,512)).astype(np.float32),feature_identity(row,identity))
        result=temp/'synthetic_results'
        commands=[['25_train_daisee_colab.py','--cache',str(cache),'--output',str(result),'--smoke','--device','cpu'],
                  ['tools/verify_daisee_results.py','--output',str(result),'--smoke']]
        log=check_root/'delivery_check.log'
        with log.open('w',encoding='utf-8') as stream:
            for command in commands:
                subprocess.run([sys.executable,*command],cwd=work,check=True,stdout=stream,stderr=subprocess.STDOUT)
        verification=json.loads((result/'verification.json').read_text())
        path=result/'ce_seed42/validation_predictions.json'
        original=path.read_bytes();records=json.loads(original);records[0]['prediction']=(records[0]['prediction']+1)%4
        atomic_json(path,records)
        corrupted=subprocess.run([sys.executable,'tools/verify_daisee_results.py','--output',str(result),'--smoke'],
                                  cwd=work,capture_output=True)
        assert corrupted.returncode!=0,'Tampered prediction was accepted'
        assert b'Prediction differs from probabilities' in corrupted.stderr,corrupted.stderr
        path.write_bytes(original)
        config_path=result/'weighted_seed42/effective_config.json'
        original=config_path.read_bytes();changed=json.loads(original);changed['config']['lr']=.7
        atomic_json(config_path,changed)
        corrupted=subprocess.run([sys.executable,'tools/verify_daisee_results.py','--output',str(result),'--smoke'],
                                  cwd=work,capture_output=True)
        assert corrupted.returncode!=0,'Changed learning rate was accepted'
        assert b'Metric differs' in corrupted.stderr,corrupted.stderr
        config_path.write_bytes(original)
        changed=json.loads(original);changed['provenance']['cache_identity']['weights_sha256']='f37072fd'+'1'*56
        atomic_json(config_path,changed)
        corrupted=subprocess.run([sys.executable,'tools/verify_daisee_results.py','--output',str(result),'--smoke'],
                                  cwd=work,capture_output=True)
        assert corrupted.returncode!=0,'Different feature provenance was accepted'
        assert b'Runs used different provenance/caches' in corrupted.stderr,corrupted.stderr
        config_path.write_bytes(original)
        atomic_json(check_root/'delivery_check.json',{'status':'passed','synthetic_only':True,
            'runs':verification['runs'],'prediction_tamper_rejected':True,'config_tamper_rejected':True,
            'different_feature_provenance_rejected':True,'bundle_files_verified':len(manifest['files']),
            'bundle_sha256':sha256(ROOT/'colab/daisee_visual_bundle_v1.zip')})
        print((check_root/'delivery_check.json').read_text())


if __name__=='__main__':main()
