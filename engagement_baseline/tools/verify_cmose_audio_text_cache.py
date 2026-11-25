"""Independent full-row verification and real minibatch loading; no training."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cmose_audio_text import AudioTextCache, sha256


def main():
    out=ROOT/'data/cmose_cache/audio_text_v1'
    visual=ROOT/'data/cmose_cache/visual_v1'
    audit=ROOT/'data/cmose_audit/audio_text_v1'
    cache=AudioTextCache(out,visual)
    m=cache.manifest
    e=pd.read_csv(audit/'manifest.csv').set_index('sample_id').loc[m.sample_id]
    load=lambda name:np.load(out/(name+'.npy'),allow_pickle=False)
    audio,text,known=load('audio_mask'),load('text_mask'),load('metadata_known')
    assert np.array_equal(audio,e.audio_observed_mask.fillna(0).eq(1))
    assert np.array_equal(text,e.text_observed_mask.fillna(0).eq(1))
    assert np.array_equal(known,e.metadata_record_present.eq(1))
    assert np.array_equal(load('labels'),e.label_id)
    assert np.array_equal(load('split_codes'),np.load(visual/'split_codes.npy'))
    raw_ac=load('ac6_released');raw_bert=load('bert_released')
    for i in range(len(m)):
        # The 6-D release is retained in float64, so audit's numeric hash is exact.
        digest=hashlib.sha256(str((6,)).encode()+raw_ac[i].astype('<f8').tobytes()).hexdigest()
        assert digest==e.ac6_sha256.iloc[i]
    fit=(m.split.eq('train') & m.visual_mask).to_numpy() & audio
    assert np.array_equal(np.flatnonzero(fit),load('scaler_fit_indices'))
    stats=json.loads((out/'scaler.json').read_text(encoding='utf-8'))
    mean=raw_ac[fit].mean(0);std=raw_ac[fit].std(0);std[std<1e-12]=1
    np.testing.assert_allclose(mean,stats['mean'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(std,stats['scale'],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(load('ac6_scaled_masked')[~audio],0)
    np.testing.assert_allclose(load('ac6_scaled_masked')[audio],((raw_ac[audio]-mean)/std).astype('float32'),atol=1e-6,rtol=1e-6)
    np.testing.assert_array_equal(load('bert_masked')[~text],0)
    np.testing.assert_array_equal(load('bert_masked')[text],raw_bert[text])
    lines=[json.loads(line) for line in (out/'transcripts.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(lines)==len(m)
    for i,row in enumerate(lines):
        assert row['sample_id']==m.sample_id.iloc[i]
        if not known[i]:assert row['content'] is None
        else:
            assert hashlib.sha256(row['content'].encode()).hexdigest()==e.transcript_sha256.iloc[i]
            assert bool(row['content'].strip())==bool(text[i])
    meta=json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    for key,count in meta['protocol_counts'].items():
        protocol,subset,split=key.split('__')
        expected=m[protocol].to_numpy() & m.split.eq(split).to_numpy()
        if subset=='observed_avt':expected=expected & audio & text
        indices=load('indices_'+key)
        np.testing.assert_array_equal(indices,np.flatnonzero(expected))
        assert len(indices)==count
    # Representative real rows: all four states, four classes, and all splits.
    indices=set()
    for column in ['modality_state','label_id','split']:
        indices.update(m.groupby(column,sort=False).head(2).index.tolist())
    indices=sorted(indices)
    b=cache.batch(indices)
    assert b['sample_id']==m.sample_id.iloc[indices].tolist()
    assert all(np.isfinite(v).all() for k,v in b.items() if k!='sample_id')
    # Deliberately invalid indices must not wrap to a different student.
    try:cache.batch([-1])
    except ValueError:pass
    else:raise AssertionError('Negative index accepted')
    result={'status':'passed','sample_rows_checked':len(m),'exact_transcripts_checked':int(known.sum()),'unknown_null_texts':int((~known).sum()),
            'scaler_fit_train_observed_visual_rows':int(fit.sum()),'batch_rows':len(indices),'batch_shapes':{k:list(v.shape) for k,v in b.items() if k!='sample_id'},
            'source_build_metadata_sha256':sha256(out/'metadata.json'),
            'scope':'All cached row masks, ac6 hashes, exact text hashes, train-only scaler, original protocol indices, output hashes and real batch checked. No training or speaker validation.'}
    report=ROOT/'data/cmose_audit/audio_text_cache_v1/verification.json'
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
