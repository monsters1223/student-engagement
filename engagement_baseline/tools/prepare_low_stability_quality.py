"""Export only existing validation raw-frame quality; no label-based cut fitting."""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'data/cmose_cache/openface_v1'
    protocol=ROOT/'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv'
    with protocol.open(encoding='utf-8-sig',newline='') as f:rows=[r for r in csv.DictReader(f) if r['split']=='validation']
    with (source/'cached_manifest.csv').open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    visual=ROOT/'data/cmose_cache/visual_v1/manifest.csv'
    with visual.open(encoding='utf-8-sig',newline='') as f:visual_byid={r['sample_id']:r for r in csv.DictReader(f)}
    index={r['sample_id']:i for i,r in enumerate(raw)}
    offsets=np.load(source/'offsets.npy',mmap_mode='r');mask=np.load(source/'valid_mask.npy',mmap_mode='r')
    out=[]
    for r in rows:
        i=index[r['sample_id']];lo,hi=int(offsets[i]),int(offsets[i+1]);n=hi-lo;v=int(mask[lo:hi].sum())
        assert n>0 and r['visual_mask']=='True' and int(raw[i]['frame_count'])==n and int(raw[i]['valid_frame_count'])==v
        assert visual_byid[r['sample_id']]['i3d_available']=='1'
        out.append(dict(sample_id=r['sample_id'],valid_frames=v,total_frames=n,valid_frame_fraction=v/n,i3d_available=True))
    assert len(out)==1870 and len({r['sample_id'] for r in out})==1870
    dest=ROOT/'data/low_stability_v1';dest.mkdir(exist_ok=True)
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    (dest/'quality.csv').write_bytes(s.getvalue().encode('utf-8-sig'))
    files=[protocol,visual,source/'cached_manifest.csv',source/'offsets.npy',source/'valid_mask.npy',dest/'quality.csv']
    result=dict(scope='Validation raw OpenFace coverage before cyclic repeats; no quality input to models',rows=1870,
        i3d_availability_note='All included validation samples satisfy frozen joint-visual inclusion; missing group is empty.',
        sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (dest/'quality_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Exported raw-frame quality for',len(out),'validation IDs.')


if __name__=='__main__':main()
