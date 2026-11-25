"""Materialize fixed main and disjoint-component auxiliary protocols; no training."""
from pathlib import Path
import hashlib,json,itertools
import numpy as np
import pandas as pd
from data_protocol import frame_indices

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/protocols/data_evaluation_protocol_v1'
REPORT=ROOT/'research/protocols/data_evaluation_protocol_v1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    paths={'config':ROOT/'configs/data_evaluation_protocol_v1.json','cmose':ROOT/'data/cmose_cache/audio_text_v1/manifest.csv',
           'visual':ROOT/'data/cmose_audit/visual_cache/manifest.csv','av_audit':ROOT/'data/cmose_audit/audio_text_v1/manifest.csv',
           'daisee':ROOT/'data/daisee_audit/video_v2/candidate_manifest.csv','builder':Path(__file__),'metrics_sampling':ROOT/'data_protocol.py'}
    sources={str(p):sha(p) for p in paths.values()}
    if (OUT/'frozen.json').exists():
        old=json.loads((OUT/'frozen.json').read_text(encoding='utf-8'))
        assert old['sources']==sources,'Inputs changed; create a new protocol version'
        for name,digest in old['outputs'].items():assert sha(OUT/name)==digest
        print('Verified frozen protocol unchanged');return
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Incomplete protocol directory; retain and use new version')
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    config=json.loads(paths['config'].read_text(encoding='utf-8'))
    c=pd.read_csv(paths['cmose'],dtype={'sample_id':str})
    v=pd.read_csv(paths['visual'],dtype={'sample_id':str}).set_index('sample_id').loc[c.sample_id]
    a=pd.read_csv(paths['av_audit'],dtype={'sample_id':str}).set_index('sample_id').loc[c.sample_id]
    parent={sid:sid for sid in c.sample_id}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(x,y):
        x,y=find(x),find(y)
        if x!=y:parent[max(x,y)]=min(x,y)
    for values in [c.shared_clip_group.tolist(),v.source_csv_sha256.tolist(),
                   [str(r.raw_volume_sha256)+':'+str(r.raw_pitch_sha256) if r.audio_observed_mask==1 else None for r in a.itertuples()]]:
        seen={}
        for sid,key in zip(c.sample_id,values):
            if key is None or pd.isna(key):continue
            if key in seen:union(sid,seen[key])
            else:seen[key]=sid
    c['component_id']=[find(sid) for sid in c.sample_id]
    def split_group(key):
        h=int(hashlib.sha256(('42:'+key).encode()).hexdigest()[:16],16)/2**64
        return 'train' if h<.7 else 'validation' if h<.85 else 'test'
    c['group_split']=c.component_id.map(split_group)
    c['include_main']=c.official_available_joint_visual
    c['exclusion_reason']=np.where(c.include_main,'','missing_i3d_or_all_openface_frames_invalid')
    c.to_csv(OUT/'cmose_all_samples.csv',index=False,encoding='utf-8-sig')
    cm=c[c.include_main].copy();cm.to_csv(OUT/'cmose_main.csv',index=False,encoding='utf-8-sig')
    grouped=cm.copy();grouped['original_split']=grouped['split'];grouped['split']=grouped['group_split']
    grouped.to_csv(OUT/'cmose_group_disjoint.csv',index=False,encoding='utf-8-sig')
    d=pd.read_csv(paths['daisee'],dtype={'sample_id':str,'subject_id':str})
    d['split']=d.split.str.lower();d['label_id']=pd.to_numeric(d.engagement,errors='coerce').astype('Int64')
    d['include_main']=d.candidate_retain_empty_packets_include.eq(1)
    d['exclusion_reason']=np.where(d.status.eq('archive_read_failed'),'crc_failure',np.where(d.has_label.eq(0),'no_split_csv_label',np.where(d.include_main,'','unresolved_video_quality')))
    d.to_csv(OUT/'daisee_all_samples.csv',index=False,encoding='utf-8-sig')
    dm=d[d.include_main].copy();dm['label_id']=dm.label_id.astype(int)
    dm['frame_indices_32']=dm.decoded_frames.map(lambda n:json.dumps(frame_indices(int(n)).tolist()))
    dm.to_csv(OUT/'daisee_main.csv',index=False,encoding='utf-8-sig')
    summaries={}
    for name,df in [('cmose_main',cm),('cmose_group_disjoint',grouped),('daisee_main',dm)]:
        counts={s:len(df[df.split.eq(s)]) for s in ['train','validation','test']}
        classes={s:[int(((df.split==s)&(df.label_id==k)).sum()) for k in range(4)] for s in counts}
        assert all(min(x)>0 for x in classes.values()),'Class missing; report failure rather than silently reroll split'
        if name=='cmose_main':assert counts==config['cmose']['main_split_counts']
        if name=='daisee_main':assert counts==config['daisee']['main_split_counts']
        summaries[name]={'counts':counts,'classes_0_1_2_3':classes}
        for s in counts:
            ids=df.loc[df.split.eq(s),'sample_id'].tolist()
            (OUT/f'{name}_{s}_ids.json').write_text(json.dumps(ids,ensure_ascii=False),encoding='utf-8')
    assert grouped.groupby('component_id').split.nunique().max()==1
    assert dm.groupby('subject_id').split.nunique().max()==1
    (OUT/'config.json').write_bytes(paths['config'].read_bytes())
    result={'status':'frozen','version':config['version'],'sources':sources,'summaries':summaries,
            'components_all_cmose':int(c.component_id.nunique()),'components_available_cmose':int(cm.component_id.nunique()),
            'group_training_requires_new_scalers':True,'outputs':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()}}
    (OUT/'frozen.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (REPORT/'frozen.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['sources','outputs']},ensure_ascii=False))

if __name__=='__main__':main()
