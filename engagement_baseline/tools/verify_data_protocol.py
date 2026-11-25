"""Independent overlap, frame sampling, metrics and provenance verification."""
from pathlib import Path
import sys,json,hashlib,itertools
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score,balanced_accuracy_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_protocol import classification_metrics
OUT=ROOT/'data/protocols/data_evaluation_protocol_v1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    meta=json.loads((OUT/'frozen.json').read_text())
    for p,d in meta['sources'].items():assert sha(p)==d
    for name,d in meta['outputs'].items():assert sha(OUT/name)==d
    c=pd.read_csv(OUT/'cmose_main.csv',dtype={'sample_id':str})
    g=pd.read_csv(OUT/'cmose_group_disjoint.csv',dtype={'sample_id':str})
    d=pd.read_csv(OUT/'daisee_main.csv',dtype={'sample_id':str,'subject_id':str})
    assert set(c.sample_id)==set(g.sample_id)
    assert c.set_index('sample_id').label_id.equals(g.set_index('sample_id').label_id)
    source=pd.read_csv(ROOT/'data/cmose_audit/audio_text_v1/manifest.csv',dtype={'sample_id':str}).set_index('sample_id').loc[g.sample_id]
    v=pd.read_csv(ROOT/'data/cmose_audit/visual_cache/manifest.csv',dtype={'sample_id':str}).set_index('sample_id').loc[g.sample_id]
    checks={}
    for name,keys in [('shared_clip',g.shared_clip_group.tolist()),('visual_csv',v.source_csv_sha256.tolist()),('observed_acoustics',[str(r.raw_volume_sha256)+':'+str(r.raw_pitch_sha256) if r.audio_observed_mask==1 else None for r in source.itertuples()])]:
        x=pd.DataFrame({'key':keys,'split':g.split.to_numpy()}).dropna()
        leaking=x.groupby('key').split.nunique().gt(1)
        assert not leaking.any()
        checks[name+'_cross_split_groups']=int(leaking.sum())
    assert d.groupby('subject_id').split.nunique().max()==1
    assert '2100552061' not in set(d.sample_id)
    assert sum(d.frame_difference_explained_by_empty_packets)==31
    assert len(d[d.split.eq('test')])==1784
    for r in d.itertuples():
        n=int(r.decoded_frames);idx=json.loads(r.frame_indices_32)
        expected=[min(int((2*k+1)*n//64),n-1) for k in range(32)]
        assert idx==expected and all(0<=i<n for i in idx)
    for name,df in [('cmose_main',c),('cmose_group_disjoint',g),('daisee_main',d)]:
        assert df.sample_id.is_unique and df.label_id.isin([0,1,2,3]).all()
        assert all(df.groupby('split').label_id.nunique()==4)
        for split in ['train','validation','test']:
            ids=json.loads((OUT/f'{name}_{split}_ids.json').read_text())
            assert ids==df.loc[df.split.eq(split),'sample_id'].tolist()
    rng=np.random.default_rng(42)
    for _ in range(20):
        y=rng.integers(0,4,100);p=rng.integers(0,4,100);m=classification_metrics(y,p)
        assert abs(m['macro_f1']-f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0))<1e-12
        assert abs(m['balanced_accuracy']-balanced_accuracy_score(y,p))<1e-12
        assert np.array_equal(m['confusion_matrix_true_rows'],confusion_matrix(y,p,labels=[0,1,2,3]))
    result={'status':'passed','checks':checks,'cmose_main_rows':len(c),'cmose_group_rows':len(g),'daisee_main_rows':len(d),'daisee_sampling_rows_checked':len(d),'metrics_random_cases_against_sklearn':20,'frozen_manifest_sha256':sha(OUT/'frozen.json'),'scope':'No training. Group isolation is input-group isolation, not unseen-person or unseen-session evaluation.'}
    dest=ROOT/'research/protocols/data_evaluation_protocol_v1/verification.json'
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
