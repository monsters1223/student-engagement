"""Align official pinned ratings with the51 selected validation cases only.

Never substitutes majority votes for published truth. Blank/NA, duplicate files,
duplicate person records and range mismatches remain explicitly visible.
"""
import csv
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'research/2026-11-29_错误案例复盘';SRC=OUT/'supervision_sources'
LABELS=['Highly Disengage','Disengage','Engage','Highly Engage']

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def seconds(t):
    a,b,c=map(float,t.split(':'));return 3600*a+60*b+c

def main():
    manifest=json.loads((SRC/'download_manifest.json').read_bytes());loaded={};fileinfo={};duplicatefiles=defaultdict(list)
    for e in manifest['files']:
        b=(SRC/e['file']).read_bytes();assert hashlib.sha256(b).hexdigest()==e['sha256']
        assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==e['git_blob_sha1']
        loaded[e['file']]=json.loads(b);fileinfo[e['file']]=e;duplicatefiles[e['sha256']].append(e['file'])
    protocol=read(ROOT/'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv')
    val={r['sample_id']:r for r in protocol if r['split']=='validation'}
    metadata={r['sample_id']:r for r in read(ROOT/'data/cmose_audit/audio_text_v1/manifest.csv')}
    priority={r['sample_id']:r for r in read(OUT/'优先人工复核案例.csv')}
    extra=read(OUT/'持续HD漏判与误报.csv')
    ids=[sid for sid,r in val.items() if r['label_id']=='0']+[r['sample_id'] for r in extra if r['label_id']!='0']
    assert len(ids)==len(set(ids))==51
    allrecords=[];summaries=[]
    for sid in ids:
        row=val[sid];m=metadata[sid];name='person'+row['person_id_within_session'];prefix='video_'+row['session_id'].zfill(2)+'-'
        records=[];seenhash=set();votes=[]
        for filename,data in loaded.items():
            if not filename.startswith(prefix):continue
            clips=[c for c in data if c['clipIdx']==int(row['clip_index'])]
            for clip in clips:
                people=[p for p in clip.get('people',[]) if p.get('name')==name]
                for p in people:
                    category=p.get('category','');exactframe=int(m['start_frame'])==clip['startFrame'] and int(m['end_frame'])==clip['endFrame']
                    timediff=max(abs(seconds(m['start_time'])-seconds(clip['startTime'])),abs(seconds(m['end_time'])-seconds(clip['endTime'])))
                    aligned=exactframe and timediff<=.05 and len(clips)==len(people)==1
                    duplicate=fileinfo[filename]['sha256'] in seenhash
                    record=dict(sample_id=sid,file=filename,category=category,note=p.get('note',''),position=p.get('position'),
                        frame_range=[clip['startFrame'],clip['endFrame']],time_range=[clip['startTime'],clip['endTime']],
                        exact_frame_range=exactframe,max_time_delta_seconds=timediff,aligned=aligned,
                        duplicate_file_content=duplicate,valid_category=category in LABELS)
                    records.append(record)
                    if aligned and category in LABELS and not duplicate:votes.append(category);seenhash.add(fileinfo[filename]['sha256'])
        counts=Counter(votes);published=LABELS[int(row['label_id'])];n=len(votes)
        tops=[k for k,v in counts.items() if v==max(counts.values())] if counts else []
        summary=dict(sample_id=sid,published_label=published,published_agreement=float(m['agreement_source']),metadata_agreement=m['agreement_metadata'],
            valid_rating_records=n,vote_counts=dict(counts),published_support_fraction=counts[published]/n if n else None,
            majority_tied_labels=tops,published_is_top_vote=published in tops,
            agreement_matches_vote_fraction=n>0 and abs(counts[published]/n-float(m['agreement_source']))<1e-10,
            unaligned_records=sum(not r['aligned'] for r in records),blank_or_NA_records=sum(not r['valid_category'] for r in records),
            identity_notes=sorted({r['note'] for r in records if r['note']}),priority=sid in priority)
        summaries.append(summary);allrecords.extend(records)
    hd=[r for r in summaries if r['published_label']==LABELS[0]]
    result=dict(status='passed',scope='45 validation HD plus6 selected validation FP only; no relabeling/test/training',
        revision=manifest['revision'],git_blob_verified_files=len(manifest['files']),
        identical_file_groups=[v for v in duplicatefiles.values() if len(v)>1],
        HD_summary=dict(n=45,with_valid_ratings=sum(r['valid_rating_records']>0 for r in hd),
            main_label_present=sum(r['published_support_fraction'] is not None and r['published_support_fraction']>0 for r in hd),
            main_is_top_vote=sum(r['published_is_top_vote'] for r in hd),agreement_matches_fraction=sum(r['agreement_matches_vote_fraction'] for r in hd),
            with_unaligned_records=sum(r['unaligned_records']>0 for r in hd),with_identity_notes=sum(bool(r['identity_notes']) for r in hd)),
        cases=summaries,rating_records=allrecords,
        limitation='Valid file records are not independently adjudicated votes. Rater roles and the label aggregation rule still require paper/author confirmation; no majority label used as ground truth.')
    (OUT/'rater_alignment_51.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (OUT/'51例原始评分对齐.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    print(json.dumps(result['HD_summary'],ensure_ascii=False))
    for r in summaries:
        if r['priority']:print(json.dumps(r,ensure_ascii=False))

if __name__=='__main__':main()
