"""Exact linear-head margin decomposition for eight fixed validation cases.

Not a modality intervention: the OpenFace embedding is I3D-attention-guided.
No training, test prediction, new checkpoint selection or threshold search.
"""
import csv
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
pilot=importlib.import_module('27_train_cmose_emoe_pilot')
OUT=ROOT/'research/2026-11-29_错误案例复盘'
NAMES=['HD','DE','EG','HE']


def main():
    torch.set_num_threads(1)
    with (OUT/'优先人工复核案例.csv').open(encoding='utf-8-sig',newline='') as f:ids=[r['sample_id'] for r in csv.DictReader(f)]
    cache,ac6,scaler,_,val,_=pilot.load_inputs();by_id={r['sample_id']:r for r in val};rows=[by_id[s] for s in ids]
    data=pilot.inputs.cmose_batch(cache,ac6,rows,scaler)
    archive=ROOT/'results/colab_frame_order_comparison_v1/cmose_frame_order_comparison_v1.zip'
    proof=pilot.read_json(archive.with_name('verification.json'));assert pilot.sha256(archive)==proof['archive_sha256']
    reports=[]
    with zipfile.ZipFile(archive) as outer:
        for seed in (42,43,44):
            with zipfile.ZipFile(io.BytesIO(outer.read(f'seed{seed}.zip'))) as z:
                ckpt=torch.load(io.BytesIO(z.read('statistics/best.pt')),map_location='cpu',weights_only=True)
                original={r['sample_id']:r for r in json.loads(z.read('statistics/validation_predictions.json'))}
                model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
                model.load_state_dict(ckpt['model']);model.eval()
                with torch.inference_mode():
                    h,attention=model.visual(data['chunks'],data['i3d'],data['chunk_mask']);logits=model.head(h)
                    low=h[:,:64]@model.head.weight[:,:64].T
                    high=h[:,64:]@model.head.weight[:,64:].T
                    torch.testing.assert_close(logits,low+high+model.head.bias,atol=2e-6,rtol=2e-6)
                for i,sid in enumerate(ids):
                    ref=original[sid];torch.testing.assert_close(logits[i],torch.tensor(ref['logits']),atol=1e-4,rtol=1e-4)
                    y=ref['target'];p=ref['prediction'];assert logits[i].argmax().item()==p
                    # Explain an error against truth, or a correct prediction against its closest rival.
                    rival=p if p!=y else max((j for j in range(4) if j!=y),key=lambda j:ref['logits'][j])
                    terms=dict(I3D_direct=float(low[i,rival]-low[i,y]),
                        I3D_guided_OpenFace=float(high[i,rival]-high[i,y]),head_bias=float(model.head.bias[rival]-model.head.bias[y]))
                    delta=float(logits[i,rival]-logits[i,y]);assert abs(sum(terms.values())-delta)<1e-5
                    reports.append(dict(sample_id=sid,seed=seed,target=NAMES[y],prediction=NAMES[p],contrast=NAMES[rival]+' minus '+NAMES[y],
                        margin=delta,**terms,valid_blocks=int(data['chunk_mask'][i].sum()),
                        attention_largest_weight=float(attention[i].max()),source_logits=ref['logits']))
    with (OUT/'八例分类边界分解.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(reports[0]));writer.writeheader();writer.writerows(reports)
    result=dict(status='passed',scope='8 fixed validation cases x3 existing statistics checkpoints; exact additive identity and saved-logit replay',
        archive_sha256=proof['archive_sha256'],cases=ids,records=reports,
        limitation='Terms are classifier score components, not causal attribution. OpenFace high embedding depends on I3D attention. Magnitudes across different checkpoints are not calibrated.')
    (OUT/'case_logit_components.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for r in reports:print(r['sample_id'],r['seed'],r['contrast'],*[round(r[k],3) for k in ('margin','I3D_direct','I3D_guided_OpenFace','head_bias')])

if __name__=='__main__':main()
