"""Build an aligned released-feature cache without modifying raw data or splits."""
import importlib.util
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from cmose_audio_text import sha256, fit_masked_scaler, apply_masked_scaler

ROOT = Path(__file__).resolve().parent
RAW = ROOT/'data/cmose_raw_data'
AUDIT = ROOT/'data/cmose_audit/audio_text_v1'
VIS = ROOT/'data/cmose_cache/visual_v1'
OUT = ROOT/'data/cmose_cache/audio_text_v1'
REPORT = ROOT/'data/cmose_audit/audio_text_cache_v1'


def dump(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    spec = importlib.util.spec_from_file_location('audit13', ROOT/'13_audit_cmose_audio_text.py')
    audit = importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    # Fingerprint actual sources before reuse/build; stale prior audits are refused.
    previous = json.loads((AUDIT/'report.json').read_text(encoding='utf-8'))
    sources = {}
    for item in previous['sources']:
        p=Path(item['path']);digest=sha256(p)
        if digest != item['sha256']:
            raise ValueError(f'Audit source changed: {p}')
        sources[str(p)] = digest
    extra=json.loads((AUDIT/'additional_findings.json').read_text(encoding='utf-8'))
    for item in extra['inputs']:
        if sha256(item['path']) != item['sha256']:
            raise ValueError('Supplemental audit source changed')
    for p in [Path(__file__),ROOT/'cmose_audio_text.py',ROOT/'02_inspect_cmose.py',ROOT/'13_audit_cmose_audio_text.py',AUDIT/'report.json',AUDIT/'additional_findings.json',AUDIT/'modality_status_and_alignment.csv',VIS/'labels.npy',VIS/'split_codes.npy']:
        sources[str(p)] = sha256(p)
    if OUT.exists():
        marker=OUT/'metadata.json'
        if not marker.exists():
            raise ValueError('Partial output exists: retain for diagnosis and choose a new version')
        old=json.loads(marker.read_text(encoding='utf-8'))
        if old['sources'] != sources or old['status'] != 'complete':
            raise ValueError('Cache provenance differs; choose a new version')
        for name,digest in old['output_sha256'].items():
            if sha256(OUT/name) != digest:
                raise ValueError(f'Incomplete/changed cached output: {name}')
        print('Verified existing complete cache; no rewrite.',flush=True)
        return
    OUT.mkdir(parents=True);REPORT.mkdir(parents=True,exist_ok=True)
    vm=pd.read_csv(VIS/'manifest.csv')
    evidence=pd.read_csv(AUDIT/'manifest.csv').set_index('sample_id').loc[vm.sample_id].reset_index()
    flags=pd.read_csv(AUDIT/'modality_status_and_alignment.csv').set_index('sample_id').loc[vm.sample_id].reset_index()
    assert evidence.sample_id.equals(vm.sample_id)
    assert np.array_equal(vm.label_id,evidence.label_id)
    assert vm.split.equals(evidence.split)
    assert np.array_equal(vm.label_id,np.load(VIS/'labels.npy'))
    n=len(vm); lookup={sid:i for i,sid in enumerate(vm.sample_id)}
    known=evidence.metadata_record_present.eq(1).to_numpy()
    audio=evidence.audio_observed_mask.fillna(0).eq(1).to_numpy()
    text=evidence.text_observed_mask.fillna(0).eq(1).to_numpy()
    visual=vm.joint_visual_available.eq(1).to_numpy()
    assert not (audio & ~known).any() and not (text & ~known).any()
    bert=np.empty((n,768),np.float32); ac=np.empty((n,6),np.float64)
    seen=set()
    print('[1/3] Read and fingerprint every released BERT/ac6 vector',flush=True)
    for sid,value in audit.inspection.iter_json_object(RAW/'new_bert_ac_dict.json',chunk_chars=8*1024*1024):
        if sid in seen or sid not in lookup:raise ValueError('Feature ID mismatch')
        seen.add(sid);i=lookup[sid]
        b=np.asarray(value['bert'],dtype=np.float64);a=np.asarray(value['acoustics'],dtype=np.float64)
        assert audit.fingerprint(b)==evidence.bert_sha256.iloc[i]
        assert audit.fingerprint(a)==evidence.ac6_sha256.iloc[i]
        bert[i]=b;ac[i]=a
    assert len(seen)==n
    training=vm.split.eq('train').to_numpy() & visual
    mean,scale=fit_masked_scaler(ac,audio,training)
    scaled=apply_masked_scaler(ac,audio,mean,scale)
    masked=bert.copy();masked[~text]=0
    transcripts={}
    print('[2/3] Extract exact transcript strings from full metadata (streaming)',flush=True)
    for count,(sid,value) in enumerate(audit.inspection.iter_json_object(RAW/'label_results_w_audio_final.json',chunk_chars=8*1024*1024),1):
        if count%1000==0:print(f'  {count} metadata records',flush=True)
        if sid in transcripts or sid not in lookup:raise ValueError('Transcript ID mismatch')
        content=value['audio']['content'];i=lookup[sid]
        import hashlib
        assert isinstance(content,str) and hashlib.sha256(content.encode()).hexdigest()==evidence.transcript_sha256.iloc[i]
        transcripts[sid]=content
    assert set(transcripts)==set(vm.loc[known,'sample_id'])
    with (OUT/'transcripts.jsonl').open('w',encoding='utf-8') as f:
        for sid,state in zip(vm.sample_id,flags.modality_state):
            f.write(json.dumps({'sample_id':sid,'content':transcripts.get(sid),'modality_state':state},ensure_ascii=False)+'\n')
    print('[3/3] Save aligned arrays, masks, original protocols and provenance',flush=True)
    arrays={'bert_released':bert,'ac6_released':ac,'bert_masked':masked,'ac6_scaled_masked':scaled,
            'audio_mask':audio,'text_mask':text,'metadata_known':known,'visual_mask':visual,
            'labels':vm.label_id.to_numpy(np.int64),'split_codes':np.load(VIS/'split_codes.npy'),
            'scaler_fit_indices':np.flatnonzero(training & audio)}
    for name,value in arrays.items():np.save(OUT/(name+'.npy'),value,allow_pickle=False)
    manifest=flags.copy();manifest.insert(0,'cache_index',np.arange(n))
    manifest['audio_mask']=audio;manifest['text_mask']=text;manifest['metadata_known']=known;manifest['visual_mask']=visual
    manifest['shared_clip_group']=evidence.session_id.astype(str)+'_'+evidence.clip_index.astype(str)
    counts={}
    for protocol in ['official_available_joint_visual','full_csv_overlap_filtered_joint_visual']:
        manifest[protocol]=vm[protocol].astype(bool)
        for subset in ['natural','observed_avt']:
            chosen=vm[protocol].eq(1).to_numpy()
            if subset=='observed_avt':chosen=chosen & audio & text
            for split in ['train','validation','test']:
                key=f'{protocol}__{subset}__{split}'
                ids=np.flatnonzero(chosen & vm.split.eq(split).to_numpy())
                np.save(OUT/('indices_'+key+'.npy'),ids,allow_pickle=False)
                counts[key]=len(ids)
    manifest.to_csv(OUT/'manifest.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'scaler.json',{'feature':'published ac6; column semantics unconfirmed','mean':mean.tolist(),'scale':scale.tolist(),'ddof':0,'constant_scale':1.,'fit_rule':'train AND joint_visual_available AND audio_mask','fit_count':int((training&audio).sum()),'note':'Additional local train-only transform; upstream normalization provenance remains unknown.'})
    output_hashes={p.name:sha256(p) for p in sorted(OUT.iterdir()) if p.is_file()}
    meta={'status':'complete','created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'sources':sources,
          'visual_manifest_sha256':sha256(VIS/'manifest.csv'),'output_sha256':output_hashes,'sample_count':n,
          'counts':{'metadata_known':int(known.sum()),'audio':int(audio.sum()),'text':int(text.sum()),'visual':int(visual.sum())},'protocol_counts':counts,
          'limitations':['Published ac6 order and original scaler unknown; not exact paper 7-D features.', 'Speaker attribution unverified; repeated classroom inputs retained and flagged.', 'No new grouped split, model training or raw waveform processing.', 'BERT is masked only, not refitted or standardized; unknown transcript is null, known empty transcript is empty string.']}
    dump(OUT/'metadata.json',meta)
    dump(REPORT/'build_report.json',meta)
    manifest.to_csv(REPORT/'manifest.csv',index=False,encoding='utf-8-sig')
    print(json.dumps({'status':'complete','counts':meta['counts'],'protocol_counts':counts},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
