"""Train/validation-only frame cache preparation; full preparation belongs in Colab."""
import csv
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from cmose_frame_order import VERSION, sample_frames, shuffle_within
from cmose_training_io import save_json_atomic

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data/cmose_cache/openface_v1'
SOURCE_FILES=('features.npy','valid_mask.npy','offsets.npy','timestamps.npy','cached_manifest.csv','cache_metadata.json')
PAYLOAD=('frames.npy','mask.npy','indices.npy','timestamps.npy')
pilot=importlib.import_module('27_train_cmose_emoe_pilot')


def verify_source():
    meta=pilot.read_json(RAW/'cache_metadata.json')
    if meta['status']!='complete':raise ValueError('Incomplete original frame cache')
    sources={name:pilot.sha256(RAW/name) for name in SOURCE_FILES}
    for name in SOURCE_FILES:
        if name!='cache_metadata.json' and sources[name]!=meta['files'][name]['sha256']:
            raise ValueError('Original frame payload differs: '+name)
    return sources


def population(smoke):
    train=pilot.inputs.rows('cmose_group_disjoint','train');val=pilot.inputs.rows('cmose_group_disjoint','validation')
    if (len(train),len(val))!=(8180,1870):raise ValueError('Unexpected frozen population')
    if smoke:train,val=pilot.smoke_rows(train,1),pilot.smoke_rows(val,2)
    return train,val


def validate_destination(folder):
    target=Path(folder).resolve()
    protected=(RAW,ROOT/'data/cmose_cache/visual_v1',ROOT/'data/cmose_cache/pilot_inputs_v1',ROOT/'data/protocols')
    for path in protected:
        path=path.resolve()
        if target==path or path in target.parents or target in path.parents:
            raise ValueError('Frame output must be separate from original inputs/protocols')
    return target


def verify_cache(folder,smoke):
    meta=pilot.read_json(folder/'metadata.json');train,val=population(smoke)
    if meta['version']!=VERSION or meta['smoke'] is not smoke or meta['rows']!=[
        dict(sample_id=r['sample_id'],cache_index=int(r['cache_index']),split=r['split']) for r in train+val]:
        raise ValueError('Frame cache population/version differs')
    if meta['fit_ids_sha256']!=pilot.json_digest([r['sample_id'] for r in train]) or meta['fit_samples']!=len(train):
        raise ValueError('Frame scaler not fitted on declared training population')
    for name in PAYLOAD:
        if pilot.sha256(folder/name)!=meta['files'][name]:raise ValueError('Prepared frame payload differs: '+name)
    frames=np.load(folder/'frames.npy',mmap_mode='r',allow_pickle=False)
    mask=np.load(folder/'mask.npy',mmap_mode='r',allow_pickle=False)
    indices=np.load(folder/'indices.npy',mmap_mode='r',allow_pickle=False)
    times=np.load(folder/'timestamps.npy',mmap_mode='r',allow_pickle=False)
    n=len(train)+len(val)
    if frames.shape!=(n,49,160) or mask.shape!=(n,160) or mask.dtype!=np.bool_ or indices.shape!=mask.shape or times.shape!=mask.shape:
        raise ValueError('Prepared frame shape/dtype differs')
    if not mask.any(axis=1).all() or not np.isfinite(frames).all() or not np.all(frames.transpose(0,2,1)[~mask]==0):
        raise ValueError('Invalid prepared observations')
    if not np.all(indices[mask]>=0) or not np.all(indices[~mask]==-1) or not np.isfinite(times[mask]).all() or not np.isnan(times[~mask]).all():
        raise ValueError('Invalid sampling provenance')
    if set(meta['files'])!=set(PAYLOAD):raise ValueError('Frame inventory differs')
    mean=np.asarray(meta['mean']);scale=np.asarray(meta['scale'])
    if mean.shape!=(49,) or scale.shape!=(49,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or not (scale>0).all():
        raise ValueError('Invalid frame scaler')
    return meta,frames,mask


def prepare(folder,smoke):
    folder=validate_destination(folder);folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'.prepare.lock'),timeout=0):
        sources=verify_source()
        sources.update({n:pilot.sha256(ROOT/n) for n in ('cmose_frame_order.py','cmose_frame_inputs.py','38_prepare_frame_order.py',
            'configs/cmose_frame_order_v1.json','data/protocols/data_evaluation_protocol_v1/frozen.json',
            'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv')})
        # Also verify existing frozen/scaler/payload identities, without predicting any test row.
        pilot.load_inputs()
        if (folder/'metadata.json').exists():
            meta,_,_=verify_cache(folder,smoke)
            if meta['sources']!=sources or meta['numpy']!=np.__version__:raise ValueError('Prepared sources/environment changed')
            print('Verified prepared frame cache',folder,flush=True);return meta
        train,val=population(smoke);rows=train+val
        with (RAW/'cached_manifest.csv').open(encoding='utf-8-sig',newline='') as f:rawrows=list(csv.DictReader(f))
        x=np.load(RAW/'features.npy',mmap_mode='r');valid=np.load(RAW/'valid_mask.npy',mmap_mode='r')
        offsets=np.load(RAW/'offsets.npy',mmap_mode='r');timestamps=np.load(RAW/'timestamps.npy',mmap_mode='r')
        n=len(rows)
        arrays={
            'frames.npy':np.lib.format.open_memmap(folder/'frames.npy',mode='w+',dtype=np.float32,shape=(n,49,160)),
            'mask.npy':np.lib.format.open_memmap(folder/'mask.npy',mode='w+',dtype=bool,shape=(n,160)),
            'indices.npy':np.lib.format.open_memmap(folder/'indices.npy',mode='w+',dtype=np.int64,shape=(n,160)),
            'timestamps.npy':np.lib.format.open_memmap(folder/'timestamps.npy',mode='w+',dtype=np.float64,shape=(n,160))}
        count=0;mean=np.zeros(49,np.float64);m2=np.zeros(49,np.float64)
        for position,row in enumerate(rows):
            index=int(row['cache_index']);original=rawrows[index]
            if original['sample_id']!=row['sample_id'] or original['label_id']!=row['label_id']:
                raise ValueError('Original/visual/protocol identity differs')
            a,b=int(offsets[index]),int(offsets[index+1]);t=np.asarray(timestamps[a:b])
            if not np.isfinite(t).all() or not (np.diff(t)>=0).all():raise ValueError('Original timestamps are invalid')
            frame,mask,selected=sample_frames(x[a:b],valid[a:b])
            arrays['frames.npy'][position]=frame;arrays['mask.npy'][position]=mask;arrays['indices.npy'][position]=selected
            times=np.full(160,np.nan);times[mask]=t[selected[mask]];arrays['timestamps.npy'][position]=times
            if position<len(train):
                values=frame[:,mask].T.astype(np.float64);size=len(values);local=values.mean(0)
                delta=local-mean;new_count=count+size
                m2+=((values-local)**2).sum(0)+delta**2*count*size/new_count
                mean+=delta*size/new_count;count=new_count
        for array in arrays.values():array.flush()
        arrays.clear()
        scale=np.sqrt(m2/count);scale[scale==0]=1
        meta=dict(version=VERSION,smoke=smoke,numpy=np.__version__,sources=sources,
            rows=[dict(sample_id=r['sample_id'],cache_index=int(r['cache_index']),split=r['split']) for r in rows],
            fit_ids_sha256=pilot.json_digest([r['sample_id'] for r in train]),fit_samples=len(train),fit_valid_positions=count,
            mean=mean.tolist(),scale=scale.tolist(),files={n:pilot.sha256(folder/n) for n in PAYLOAD})
        save_json_atomic(folder/'metadata.json',meta);verify_cache(folder,smoke)
        print('Prepared frame cache',len(train),len(val),'smoke',smoke,flush=True);return meta


class FrameInputs:
    def __init__(self,folder,smoke,cache,ac6,scaler,seed,variant,device):
        self.meta,self.frames,self.mask=verify_cache(folder,smoke)
        self.lookup={r['sample_id']:i for i,r in enumerate(self.meta['rows'])}
        self.cache,self.ac6,self.scaler=cache,ac6,scaler
        self.seed,self.variant,self.device=seed,variant,device

    def __call__(self,rows):
        data=pilot.inputs.cmose_batch(self.cache,self.ac6,rows,self.scaler)
        if self.variant!='statistics':
            idx=[self.lookup[r['sample_id']] for r in rows];mask=np.asarray(self.mask[idx])
            x=(np.asarray(self.frames[idx],np.float64)-np.asarray(self.meta['mean'])[None,:,None])/np.asarray(self.meta['scale'])[None,:,None]
            x=np.where(mask[:,None,:],x,0).astype(np.float32)
            data['chunks']=torch.from_numpy(x);data['chunk_mask']=torch.from_numpy(mask)
            if self.variant=='within_shuffle':
                data['chunks'],_=shuffle_within(data['chunks'],data['chunk_mask'],[r['sample_id'] for r in rows],self.seed)
        return {k:v.to(self.device) for k,v in data.items()}
