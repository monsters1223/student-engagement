"""Frozen DAiSEE input, cache provenance, and temporal classification head."""
import csv
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT/'data/protocols/data_evaluation_protocol_v1'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False)


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)


def atomic_checkpoint(path,value):
    path=Path(path);temp=path.with_suffix('.partial')
    torch.save(value,temp);os.replace(temp,path)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)


def manifest_rows(split):
    if split not in ['train','validation']:raise ValueError('Development only: test disabled')
    frozen=json.loads((PROTOCOL/'frozen.json').read_text(encoding='utf-8'))
    path=PROTOCOL/'daisee_main.csv'
    if sha256(path)!=frozen['outputs']['daisee_main.csv']:raise ValueError('Changed protocol manifest')
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if r['split']==split]


def smoke_rows(rows,count):
    selected=[]
    for label in range(4):
        selected.extend([r for r in rows if int(r['label_id'])==label][:count//4])
    if len(selected)!=count:raise ValueError('Smoke requires all four classes')
    return selected


def freeze_encoder(encoder):
    encoder.requires_grad_(False);encoder.eval();return encoder


def extract_frames(encoder,frames,device,frame_batch):
    if frame_batch<1 or len(frames)!=32:raise ValueError('Expected 32 frames and positive batch size')
    encoder.eval()
    with torch.inference_mode():
        x=torch.cat([encoder(frames[i:i+frame_batch].to(device)).float().cpu()
                     for i in range(0,32,frame_batch)]).numpy()
    if x.shape!=(32,512) or not np.isfinite(x).all():raise ValueError('Invalid visual features')
    return x


def feature_identity(row,identity):
    return {'cache':identity,'sample_id':row['sample_id'],'member_sha256':row['sha256'],
            'frame_indices_32':json.loads(row['frame_indices_32'])}


def save_feature(path,x,identity):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    x=np.asarray(x,dtype=np.float32)
    if x.shape!=(32,512) or not np.isfinite(x).all():raise ValueError('Invalid features')
    with path.with_suffix('.partial').open('wb') as f:
        np.savez(f,features=x,identity=canonical(identity),
                 feature_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    os.replace(path.with_suffix('.partial'),path)


def load_feature(path,identity):
    try:
        with np.load(path,allow_pickle=False) as data:
            x=data['features']
            if str(data['identity'])!=canonical(identity):raise ValueError('Feature source differs')
            if x.shape!=(32,512) or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('Invalid feature')
            if str(data['feature_sha256'])!=hashlib.sha256(x.tobytes()).hexdigest():raise ValueError('Feature digest differs')
            return x
    except Exception as e:raise ValueError(f'Cannot reuse cache {path}: {e}') from e


def decode_clip(archive,row,temp_root=None):
    import cv2
    payload=archive.read(row['zip_member'])
    if hashlib.sha256(payload).hexdigest()!=row['sha256']:raise ValueError('Video member SHA256 differs: '+row['sample_id'])
    indices=json.loads(row['frame_indices_32']);wanted=set(indices);images={}
    with tempfile.TemporaryDirectory(dir=temp_root) as t:
        path=Path(t)/('clip'+row['extension']);path.write_bytes(payload)
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
        try:
            count=0
            while cap.grab():
                if count in wanted:
                    ok,img=cap.retrieve()
                    if not ok:raise ValueError('Frame retrieve failed: '+row['sample_id'])
                    h,w=img.shape[:2];ratio=256/min(h,w)
                    img=cv2.resize(img,(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_LINEAR)
                    top=(img.shape[0]-224)//2;left=(img.shape[1]-224)//2
                    images[count]=img[top:top+224,left:left+224,::-1]
                count+=1
        finally:cap.release()
    if count!=int(float(row['decoded_frames'])) or set(images)!=wanted:raise ValueError('Decoded count differs: '+row['sample_id'])
    x=np.stack([images[i] for i in indices]).astype(np.float32)/255
    x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return torch.from_numpy(x.transpose(0,3,1,2).copy())


class TemporalHead(nn.Module):
    def __init__(self,dropout=.2):
        super().__init__()
        self.temporal=nn.Sequential(nn.Conv1d(512,128,3,padding=1),nn.ReLU(),nn.Dropout(dropout))
        self.head=nn.Linear(128,4)

    def forward(self,x):
        return self.head(self.temporal(x.transpose(1,2)).mean(2))
