"""Bounded fixed-checkpoint audit: all45 validation HD and6 persistent FP cases.

Score-term removal is diagnostic, not a retrained modality baseline or a proposed
model. I3D-guided temporal embeddings remain unchanged. No test/training/tuning.
"""
import csv
import hashlib
import importlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
pilot=importlib.import_module('27_train_cmose_emoe_pilot')
OUT=ROOT/'research/2026-11-29_错误案例复盘'


def main():
    torch.set_num_threads(1)
    cache,ac6,scaler,_,val,_=pilot.load_inputs();by_id={r['sample_id']:r for r in val}
    with (OUT/'持续HD漏判与误报.csv').open(encoding='utf-8-sig',newline='') as f:
        fp=[r['sample_id'] for r in csv.DictReader(f) if r['label_id']!='0']
    ids=[r['sample_id'] for r in val if r['label_id']=='0']+fp;assert len(ids)==len(set(ids))==51
    rows=[by_id[s] for s in ids]
    source=ROOT/'results/colab_frame_order_comparison_v1/cmose_frame_order_comparison_v1.zip'
    proof=pilot.read_json(source.with_name('verification.json'));assert proof['status']=='passed' and pilot.sha256(source)==proof['archive_sha256']
    records=[];summaries={}
    with zipfile.ZipFile(source) as outer:
        for seed in (42,43,44):
            with zipfile.ZipFile(io.BytesIO(outer.read(f'seed{seed}.zip'))) as z:
                ckpt=torch.load(io.BytesIO(z.read('statistics/best.pt')),weights_only=True,map_location='cpu')
                original={r['sample_id']:r for r in json.loads(z.read('statistics/validation_predictions.json'))}
            model=pilot.inputs.CMOSEPilot(pilot.read_json(pilot.inputs.CONFIG)['cmose']['backbone'],'visual')
            model.load_state_dict(ckpt['model']);model.eval();current=[]
            for start in range(0,len(rows),8):
                chosen=rows[start:start+8];data=pilot.inputs.cmose_batch(cache,ac6,chosen,scaler)
                with torch.inference_mode():
                    h,attention=model.visual(data['chunks'],data['i3d'],data['chunk_mask']);z=model.head(h)
                    lo=h[:,:64]@model.head.weight[:,:64].T;hi=h[:,64:]@model.head.weight[:,64:].T;bias=model.head.bias
                    torch.testing.assert_close(z,lo+hi+bias,atol=1e-5,rtol=2e-6)
                for i,row in enumerate(chosen):
                    sid=row['sample_id'];ref=original[sid];y=ref['target'];p=ref['prediction']
                    torch.testing.assert_close(z[i],torch.tensor(ref['logits']),atol=1e-4,rtol=1e-4);assert z[i].argmax().item()==p
                    rival=p if p!=y else max((k for k in range(4) if k!=y),key=lambda k:ref['logits'][k])
                    terms=[float(t[i,rival]-t[i,y]) for t in (lo,hi)]+[float(bias[rival]-bias[y])]
                    assert abs(sum(terms)-float(z[i,rival]-z[i,y]))<1e-5
                    r=dict(sample_id=sid,seed=seed,target=y,prediction=p,
                        without_direct_prediction=int((hi[i]+bias).argmax()),without_temporal_prediction=int((lo[i]+bias).argmax()),
                        rival=rival,margin=float(z[i,rival]-z[i,y]),I3D_direct=terms[0],I3D_guided_OpenFace=terms[1],bias=terms[2],
                        valid_blocks=int(data['chunk_mask'][i].sum()),attention_max=float(attention[i].max()))
                    records.append(r);current.append(r)
            hd=[r for r in current if r['target']==0];wrong=[r for r in hd if r['prediction']!=0];correct=[r for r in hd if r['prediction']==0]
            summary=dict(HD_total=45,HD_correct=len(correct),HD_wrong=len(wrong),
                wrong_HD_direct_supports_wrong=sum(r['I3D_direct']>0 for r in wrong),
                wrong_HD_temporal_supports_truth=sum(r['I3D_guided_OpenFace']<0 for r in wrong),
                correct_HD_direct_supports_truth=sum(r['I3D_direct']<0 for r in correct))
            for field in ('without_direct_prediction','without_temporal_prediction'):
                summary[field]=dict(HD_correct=sum(r[field]==0 for r in hd),
                    HD_rescued=sum(r['prediction']!=0 and r[field]==0 for r in hd),HD_lost=sum(r['prediction']==0 and r[field]!=0 for r in hd),
                    selected_nonHD_predicted_HD=sum(r[field]==0 for r in current if r['target']!=0))
            summaries[str(seed)]=summary
    with (OUT/'HD及持续误报分支核查.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    result=dict(status='passed',scope='51 fixed validation cases x3 existing statistics best checkpoints; limited8-row batches',
        archive_sha256=proof['archive_sha256'],summaries=summaries,records=records,
        limitation='No independent modality baseline: high embedding retains I3D attention; score term removal is uncalibrated. Selected nonHD cases cannot estimate full specificity. No weights or thresholds chosen.')
    (OUT/'branch_audit_51.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summaries,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
