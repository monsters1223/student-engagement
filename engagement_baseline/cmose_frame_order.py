"""Full-clip OpenFace sampling and fixed within-segment order control."""
import hashlib
import importlib
import json

import numpy as np
import torch
from torch import nn
from cmose_visual import VisualBackbone, TemporalBlock

MODES=('statistics','ordered','within_shuffle')
VERSION='cmose_frame_order_v1'
BLOCKS=20
PER_BLOCK=8
LENGTH=BLOCKS*PER_BLOCK


def sample_frames(features,valid):
    x=np.asarray(features);mask=np.asarray(valid,dtype=bool)
    if x.ndim!=2 or x.shape[1]!=49 or not len(x) or mask.shape!=(len(x),) or not mask.any() or not np.isfinite(x[mask]).all():
        raise ValueError('Expected finite valid OpenFace frames')
    original=np.arange(len(x))
    # Matches existing visual_v1 chunk boundaries, including inherited short loops.
    if len(x)<250:original=np.tile(original,250//len(x)+1)
    output=np.zeros((49,LENGTH),np.float32);observed=np.zeros(LENGTH,bool);indices=np.full(LENGTH,-1,np.int64)
    for block,positions in enumerate(np.array_split(original,BLOCKS)):
        for sub,local in enumerate(np.array_split(np.arange(len(positions)),PER_BLOCK)):
            if not len(local):continue
            good=local[mask[positions[local]]]
            if not len(good):continue
            center=(float(local[0])+float(local[-1]))/2
            picked=int(positions[good[np.argmin(np.abs(good-center))]])
            slot=block*PER_BLOCK+sub;output[:,slot]=x[picked];observed[slot]=True;indices[slot]=picked
    if not observed.any():raise ValueError('Sampling lost all valid observations')
    return output,observed,indices


def shuffle_within(chunks,mask,ids,seed):
    if chunks.shape!=(len(ids),49,LENGTH) or mask.shape!=(len(ids),LENGTH) or mask.dtype!=torch.bool:
        raise ValueError('Expected aligned frame tensors and bool masks')
    output=chunks.clone();permutations=[];valid=mask.detach().cpu().numpy()
    for row,sid in enumerate(ids):
        blocks=[]
        for block in range(BLOCKS):
            slots=np.flatnonzero(valid[row,block*PER_BLOCK:(block+1)*PER_BLOCK])+block*PER_BLOCK
            key=json.dumps([VERSION,int(seed),sid,block],separators=(',',':')).encode()
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest(),'big'))
            source=rng.permutation(slots);blocks.append(source.tolist())
            if len(slots):
                dst=torch.as_tensor(slots,device=chunks.device);src=torch.as_tensor(source,device=chunks.device)
                output[row,:,dst]=chunks[row,:,src]
        permutations.append(blocks)
    return output,permutations


class FrameBackbone(VisualBackbone):
    def __init__(self,seed,config):
        # Recreate the original backbone common tensors without consuming dropout RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            super().__init__(**config)
            torch.random.default_generator.manual_seed(seed+200000)
            self.tcn[0]=TemporalBlock(49,config['hidden_dim'],config['kernel_size'],1,config['dropout'])

    def forward(self,chunks,i3d,chunk_mask):
        if chunks.ndim!=3 or chunks.shape[1]!=49 or i3d.shape!=(len(chunks),1024) or chunk_mask.shape!=(len(chunks),chunks.shape[2]):
            raise ValueError('Frame input shape differs')
        if chunk_mask.dtype!=torch.bool or not chunk_mask.any(dim=1).all():raise ValueError('No valid frame or invalid mask')
        temporal=self.tcn(chunks.masked_fill(~chunk_mask[:,None,:],0))
        query=self.attention_query(i3d)
        scores=torch.einsum('bc,bct->bt',query,temporal)
        attention=torch.softmax(scores.masked_fill(~chunk_mask,-torch.inf),dim=1)
        high=torch.einsum('bct,bt->bc',temporal,attention)
        return torch.cat((self.i3d_projection(i3d),high),dim=1),attention


def make_model(seed,mode):
    if mode not in MODES:raise ValueError('Unknown input variant')
    inputs=importlib.import_module('18_prepare_baseline_inputs')
    config=json.loads(inputs.CONFIG.read_text(encoding='utf-8'))['cmose']['backbone']
    torch.manual_seed(seed)
    model=inputs.CMOSEPilot(config,'visual')
    if mode!='statistics':model.visual=FrameBackbone(seed,config)
    return model


def digest_common(model):
    engine=importlib.import_module('27_train_cmose_emoe_pilot')
    # All layers except the changed first temporal block must match statistics/frame.
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        if name.startswith('visual.tcn.0.'):continue
        a=t.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name,a.dtype.str,a.shape]).encode()+a.tobytes())
    return h.hexdigest()
