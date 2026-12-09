"""Bounded case-based analysis of audited validation predictions; no model inference.

No training, test selection, relabeling, filtering or threshold optimization.
"""
import csv
import hashlib
import io
import json
import statistics
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research/2026-11-29_错误案例复盘'
LABELS=['HD','DE','EG','HE']


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    protocol=ROOT/'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv'
    allrows=read_csv(protocol);train=[r for r in allrows if r['split']=='train'];val=[r for r in allrows if r['split']=='validation']
    assert len(train)==8180 and len(val)==1870
    by_id={r['sample_id']:r for r in val}
    meta_path=ROOT/'data/cmose_audit/audio_text_v1/manifest.csv'
    quality_path=ROOT/'data/cmose_cache/openface_v1/cached_manifest.csv'
    meta={r['sample_id']:r for r in read_csv(meta_path)};quality={r['sample_id']:r for r in read_csv(quality_path)}
    issues_path=ROOT/'data/cmose_audit/audio_text_v1/issues.csv'
    alt={r['sample_id']:r['detail'] for r in read_csv(issues_path) if r['kind']=='metadata_label_mismatch'}
    archive=ROOT/'results/colab_frame_order_comparison_v1/cmose_frame_order_comparison_v1.zip'
    proof=json.loads(archive.with_name('verification.json').read_text(encoding='utf-8'))
    assert proof['status']=='passed' and proof['smoke'] is False and sha(archive)==proof['archive_sha256']
    runs={}
    with zipfile.ZipFile(archive) as outer:
        for seed in (42,43,44):
            with zipfile.ZipFile(io.BytesIO(outer.read(f'seed{seed}.zip'))) as z:
                for variant in ('statistics','ordered','within_shuffle'):
                    records=json.loads(z.read(variant+'/validation_predictions.json'));d={r['sample_id']:r for r in records}
                    assert len(d)==len(records)==1870 and set(d)==set(by_id)
                    assert all(r['target']==int(by_id[s]['label_id']) for s,r in d.items())
                    runs[f'{variant}_{seed}']=d
    cases=[]
    for row in val:
        sid=row['sample_id'];y=int(row['label_id']);m=meta[sid];q=quality[sid]
        ps=[d[sid]['prediction'] for d in runs.values()];correct=sum(p==y for p in ps);hd=sum(p==0 for p in ps)
        category=('HD_all9_wrong' if correct==0 else 'HD_all9_correct' if correct==9 else 'HD_unstable') if y==0 else (
            'nonHD_HD_FP_at_least6' if hd>=6 else 'nonHD_HD_FP_occasional' if hd else 'nonHD_no_HD_FP')
        r=dict(sample_id=sid,label=LABELS[y],label_id=y,category=category,correct_models_of9=correct,HD_predictions_of9=hd,
            predictions=' '.join(LABELS[p] for p in ps),agreement_source=float(m['agreement_source']),
            agreement_metadata=m['agreement_metadata'],metadata_label_conflict=row['metadata_label_conflict'],
            alternate_metadata_label=alt.get(sid,''),valid_frame_fraction=float(q['valid_frame_fraction']),
            valid_frames=int(q['valid_frame_count']),total_frames=int(q['frame_count']),
            modality_state=row['modality_state'],session_id=row['session_id'],person_id=row['person_id_within_session'],
            clip_index=row['clip_index'],start_time=m['start_time'],end_time=m['end_time'],
            source_frame_start=m['start_frame'],source_frame_end=m['end_frame'],source_csv=q['zip_member'],
            csv_label_conflict=q['source_csv_label_conflict'],cache_index=int(row['cache_index']))
        for v in ('statistics','ordered','within_shuffle'):
            r[v+'_correct_of3']=sum(runs[f'{v}_{s}'][sid]['prediction']==y for s in (42,43,44))
        cases.append(r)
    lookup={r['sample_id']:r for r in cases}
    groups={}
    for name in sorted({r['category'] for r in cases}):
        rows=[r for r in cases if r['category']==name]
        groups[name]=dict(n=len(rows),agreement_counts=dict(Counter(str(r['agreement_source']) for r in rows)),
            agreement_median=statistics.median(r['agreement_source'] for r in rows),
            agreement_le_half=sum(r['agreement_source']<=.5 for r in rows),
            metadata_conflict=sum(r['metadata_label_conflict']=='True' for r in rows),
            tracking_below_half=sum(r['valid_frame_fraction']<.5 for r in rows),
            tracking_below_005=sum(r['valid_frame_fraction']<.05 for r in rows),
            natural_V=sum(r['modality_state']=='no_speech_marked' for r in rows),
            ids=[r['sample_id'] for r in rows])
    per_class={LABELS[c]:dict(support=sum(r['label_id']==c for r in cases),all9_wrong=sum(r['label_id']==c and r['correct_models_of9']==0 for r in cases)) for c in range(4)}
    selected=['video15_53_person5','video10_99_person7','video6_103_person10','video7_149_person10',
              'video7_274_person10','video7_20_person8','video10_79_person6']
    good=sorted([r for r in cases if r['category']=='HD_all9_correct'],key=lambda r:(-r['agreement_source'],r['sample_id']))
    if good:selected.append(good[0]['sample_id'])
    for name,rows in [('全部验证案例索引.csv',cases),('优先人工复核案例.csv',[lookup[s] for s in selected]),
                      ('持续HD漏判与误报.csv',[r for r in cases if r['category'] in ('HD_all9_wrong','nonHD_HD_FP_at_least6')])]:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(rows)
    raw=ROOT/'data/cmose_cache/openface_v1'
    original_meta=json.loads((raw/'cache_metadata.json').read_text(encoding='utf-8'))
    rawfiles=[raw/n for n in ('features.npy','valid_mask.npy','timestamps.npy','offsets.npy')]
    for p in rawfiles:assert sha(p)==original_meta['files'][p.name]['sha256']
    inputs={p.relative_to(ROOT).as_posix():sha(p) for p in (archive,protocol,meta_path,quality_path,issues_path,Path(__file__),*rawfiles)}
    summary=dict(scope='Existing validation predictions and metadata only; prediction-selected exploratory groups, no independent causal inference',
        model_order=list(runs),groups=groups,per_class=per_class,selected_cases=selected,sources=inputs,
        caveats=['Nine correlated models are not nine independent samples.','Agreement is the released field, not a verified probability that a label is correct.',
                 'Metadata alternative labels do not replace primary labels.','No local original video; cannot adjudicate engagement semantics from OpenFace traces.'])
    (OUT/'case_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Raw observations for eight selected cases, not model attribution or new inference.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw=ROOT/'data/cmose_cache/openface_v1'
    x=np.load(raw/'features.npy',mmap_mode='r');mask=np.load(raw/'valid_mask.npy',mmap_mode='r')
    t=np.load(raw/'timestamps.npy',mmap_mode='r');off=np.load(raw/'offsets.npy',mmap_mode='r')
    fig,axes=plt.subplots(len(selected),3,figsize=(16,2.5*len(selected)),squeeze=False,layout='constrained')
    for i,sid in enumerate(selected):
        r=lookup[sid];idx=r['cache_index'];a,b=int(off[idx]),int(off[idx+1]);valid=np.asarray(mask[a:b]);xx=np.asarray(x[a:b]);time=np.asarray(t[a:b]);time=time-time[0]
        axes[i,0].step(time,valid.astype(float),where='mid',color='black');axes[i,0].set_ylim(-.1,1.1)
        axes[i,0].set_title(f"{sid} | y={r['label']} | valid={r['valid_frames']}/{r['total_frames']}",fontsize=9)
        for j,name in [(11,'Rx'),(12,'Ry'),(13,'Rz')]:
            values=np.where(valid,xx[:,j],np.nan);axes[i,1].plot(time,values,label=name,lw=.8,marker='.',markersize=2)
        axes[i,1].set_title('Head rotation (radians); invalid frames are gaps',fontsize=9);axes[i,1].legend(fontsize=7,ncol=3)
        for j,name in [(6,'gaze_x'),(7,'gaze_y')]:axes[i,2].plot(time,np.where(valid,xx[:,j],np.nan),label=name,lw=.8,marker='.',markersize=2)
        axes[i,2].set_title(f"Gaze angles | agreement={r['agreement_source']:.2f}; preds {r['predictions']}",fontsize=8)
        axes[i,2].legend(fontsize=7,ncol=2)
        for ax in axes[i]:ax.set_xlabel('Original timestamp (s)');ax.grid(alpha=.2)
    fig.savefig(OUT/'selected_case_traces.png',dpi=140);plt.close(fig)
    # Compact view of the concrete tracking failures; retain isolated observations.
    fig,axes=plt.subplots(2,2,figsize=(12,5),layout='constrained')
    for i,sid in enumerate(['video7_274_person10','video7_20_person8']):
        r=lookup[sid];idx=r['cache_index'];a,b=int(off[idx]),int(off[idx+1]);valid=np.asarray(mask[a:b]);time=np.asarray(t[a:b]);time=time-time[0]
        xx=np.asarray(x[a:b])
        axes[i,0].step(time,valid.astype(float),where='mid',color='black');axes[i,0].scatter(time[valid],np.ones(valid.sum()),color='red',s=18)
        axes[i,0].set_ylim(-.1,1.2);axes[i,0].set_title(f"{sid}: {r['valid_frames']}/{r['total_frames']} valid frames",fontsize=10)
        for j,name in [(11,'Rx'),(12,'Ry'),(13,'Rz')]:axes[i,1].scatter(time[valid],xx[valid,j],label=name,s=18)
        axes[i,1].set_title(f"label={r['label']}; HD predictions={r['HD_predictions_of9']}/9",fontsize=10)
        axes[i,1].legend(ncol=3,fontsize=8)
        for ax in axes[i]:ax.set_xlabel('Original timestamp (s)');ax.grid(alpha=.2)
    fig.savefig(OUT/'tracking_failure_cases.png',dpi=140);plt.close(fig)
    print(json.dumps(dict(groups=groups,per_class=per_class,selected=selected),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
