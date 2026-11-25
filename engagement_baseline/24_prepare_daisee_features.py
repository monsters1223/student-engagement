"""Colab-only pretrained extraction; per-clip atomic caches resume on Drive."""
import argparse
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
import time
import zipfile
from pathlib import Path
import torch
import torchvision
from daisee_visual import (ROOT, PROTOCOL, sha256, atomic_json, canonical, manifest_rows,
    smoke_rows, freeze_encoder, decode_clip, extract_frames, feature_identity, load_feature, save_feature, seed_all)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--frame-batch',type=int,default=32)
    args=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('Select Colab GPU runtime')
    if args.frame_batch<1:raise ValueError('frame-batch must be positive')
    seed_all(0)
    config=json.loads((ROOT/'configs/daisee_visual_v1.json').read_text())
    print('Loading explicit ImageNet pretrained weights',flush=True)
    weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    if weights.url!=config['weights_url']:raise ValueError('Unexpected weight URL')
    weight_file=Path(torch.hub.get_dir())/'checkpoints'/Path(weights.url).name
    # Explicit check_hash; then record full SHA256, including when hub reuses a file.
    state=torch.hub.load_state_dict_from_url(weights.url,check_hash=True,map_location='cpu')
    weight_hash=sha256(weight_file)
    if not weight_hash.startswith(config['weight_sha256_prefix']):raise ValueError('Pretrained weight digest mismatch')
    encoder=torchvision.models.resnet18(weights=None);encoder.load_state_dict(state)
    encoder.fc=torch.nn.Identity();encoder=freeze_encoder(encoder).cuda()
    import cv2
    identity={'version':config['version'],'config_sha256':sha256(ROOT/'configs/daisee_visual_v1.json'),
              'protocol_sha256':sha256(PROTOCOL/'frozen.json'),'manifest_sha256':sha256(PROTOCOL/'daisee_main.csv'),
              'weights_url':weights.url,'weights_sha256':weight_hash,
              'implementation':{n:sha256(ROOT/n) for n in ['daisee_visual.py','24_prepare_daisee_features.py']},
              'torch':torch.__version__,'torchvision':torchvision.__version__,'opencv':cv2.__version__,
              'numpy':__import__('numpy').__version__,'frame_batch':args.frame_batch,
              'device':torch.cuda.get_device_name(0),'feature_dtype':'float32','smoke':args.smoke}
    args.cache.mkdir(parents=True,exist_ok=True)
    meta=args.cache/'identity.json'
    if meta.exists() and canonical(json.loads(meta.read_text()))!=canonical(identity):
        raise ValueError('Cache identity differs: use separate cache directory')
    atomic_json(meta,identity)
    started=time.monotonic();total=0;reused=0
    with zipfile.ZipFile(args.archive) as archive:
        for split,count in [('train',8),('validation',16)]:
            rows=manifest_rows(split)
            if args.smoke:rows=smoke_rows(rows,count)
            for i,row in enumerate(rows):
                path=args.cache/split/(row['sample_id']+'.npz')
                source=feature_identity(row,identity)
                if path.exists():load_feature(path,source);reused+=1
                else:
                    frames=decode_clip(archive,row)
                    x=extract_frames(encoder,frames,'cuda',args.frame_batch)
                    save_feature(path,x,source)
                total+=1
                if (i+1)%25==0 or i+1==len(rows):
                    print(f'{split} {i+1}/{len(rows)}, elapsed {time.monotonic()-started:.1f}s',flush=True)
    atomic_json(args.cache/'complete.json',{'identity':identity,'total':total,'reused':reused,
                'seconds_this_invocation':time.monotonic()-started})
    print('Feature cache complete',flush=True)


if __name__=='__main__':main()
