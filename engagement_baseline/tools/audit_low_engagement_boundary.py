"""Audit all validation annotation boundaries without changing training/evaluation labels.

Only independently range-aligned, nonempty rating records enter strict support
counts. Missing source metadata is reported separately; majority is not truth.
"""
import csv
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'research/2026-11-29_错误案例复盘/supervision_sources'
OUT=ROOT/'research/2026-11-30_低参与边界核查'
LABELS=['Highly Disengage','Disengage','Engage','Highly Engage']

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def seconds(x):
    a,b,c=map(float,x.split(':'));return a*3600+b*60+c

def main():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((SRC/'boundary_download_manifest.json').read_bytes());indices={};verified=[]
    for e in manifest['files']:
        b=(SRC/e['file']).read_bytes()
        assert len(b)==e['bytes'] and hashlib.sha256(b).hexdigest()==e['sha256']
        assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==e['git_blob_sha1']
        index=defaultdict(list)
        for clip in json.loads(b):index[int(clip['clipIdx'])].append(clip)
        indices[e['file']]=(e,index);verified.append(e['file'])
    protocol=ROOT/'data/protocols/data_evaluation_protocol_v1/cmose_group_disjoint.csv'
    rows=[r for r in read(protocol) if r['split']=='validation'];assert len(rows)==1870
    assert len({r['sample_id'] for r in rows})==len(rows)
    assert Counter(int(r['label_id']) for r in rows)=={0:45,1:340,2:1321,3:164}
    metadata_path=ROOT/'data/cmose_audit/audio_text_v1/manifest.csv'
    metadata={r['sample_id']:r for r in read(metadata_path)}
    output=[];records=[]
    for row in rows:
        sid=row['sample_id'];meta=metadata[sid];target=int(row['label_id']);prefix='video_'+row['session_id'].zfill(2)+'-'
        name='person'+row['person_id_within_session'];votes=[];candidate=[];seen=set();notes=[];range_bad=0;blanks=0;matches=0
        hasrange=all(meta.get(k) not in ('',None) for k in ('start_frame','end_frame','start_time','end_time'))
        for filename,(e,index) in indices.items():
            if not filename.startswith(prefix):continue
            clips=index.get(int(row['clip_index']),[])
            for clip in clips:
                people=[x for x in clip.get('people',[]) if x.get('name')==name]
                for person in people:
                    category=person.get('category','');matches+=1
                    if category not in LABELS:blanks+=1
                    notes.extend([person['note']] if person.get('note') else [])
                    exact=False;dt=None
                    if hasrange:
                        dt=max(abs(seconds(meta['start_time'])-seconds(clip['startTime'])),abs(seconds(meta['end_time'])-seconds(clip['endTime'])))
                        exact=int(meta['start_frame'])==clip['startFrame'] and int(meta['end_frame'])==clip['endFrame'] and dt<=.05
                    aligned=exact and len(clips)==len(people)==1
                    if hasrange and not aligned:range_bad+=1
                    duplicate=e['sha256'] in seen
                    if category in LABELS and not duplicate:
                        candidate.append(category)
                        if aligned:votes.append(category)
                        seen.add(e['sha256'])
                    records.append(dict(sample_id=sid,file=filename,category=category,note=person.get('note',''),
                        aligned=aligned,has_reference_range=hasrange,duplicate_file_content=duplicate,max_time_delta=dt))
        counts=Counter(votes);n=len(votes);label=LABELS[target];support=counts[label];candidate_counts=Counter(candidate)
        binary_count=sum(v for k,v in counts.items() if (LABELS.index(k)<2)==(target<2))
        def state(k,binary=False):
            return 'no_aligned_votes' if not n else 'strict_majority' if 2*k>n else 'tie' if 2*k==n else ('opposite_majority' if binary else 'below_half')
        maxvote=max(counts.values()) if n else 0
        output.append(dict(sample_id=sid,label_id=target,label=label,low_target=int(target<2),component_id=row['component_id'],
            valid_aligned_votes=n,identity_candidate_votes=len(candidate),vote_counts=dict(counts),
            identity_candidate_vote_counts=dict(candidate_counts),
            identity_candidate_agreement_matches=bool(candidate) and abs(candidate_counts[label]/len(candidate)-float(meta['agreement_source']))<1e-10,
            four_class_support=support/n if n else None,binary_support=binary_count/n if n else None,
            four_class_state=state(support),binary_state=state(binary_count,binary=True),
            four_class_is_unique_top=n>0 and support==maxvote and list(counts.values()).count(maxvote)==1,
            four_class_is_tied_top=n>0 and support==maxvote and list(counts.values()).count(maxvote)>1,
            published_agreement=float(meta['agreement_source']),
            agreement_matches=n>0 and abs(support/n-float(meta['agreement_source']))<1e-10,
            has_reference_range=hasrange,range_bad_records=range_bad,matching_records=matches,blank_NA_records=blanks,
            notes=' | '.join(sorted(set(notes))),metadata_label_conflict=row['metadata_label_conflict'],modality_state=row['modality_state']))
    summaries={}
    for key,chosen in [('HD',[r for r in output if r['label_id']==0]),('DE',[r for r in output if r['label_id']==1]),
                       ('EG',[r for r in output if r['label_id']==2]),('HE',[r for r in output if r['label_id']==3]),
                       ('LOW',[r for r in output if r['low_target']]),('HIGH',[r for r in output if not r['low_target']]),('ALL',output)]:
        summaries[key]=dict(n=len(chosen),aligned=sum(r['valid_aligned_votes']>0 for r in chosen),
            four_class=dict(Counter(r['four_class_state'] for r in chosen)),binary=dict(Counter(r['binary_state'] for r in chosen)),
            four_class_unique_top=sum(r['four_class_is_unique_top'] for r in chosen),
            four_class_tied_top=sum(r['four_class_is_tied_top'] for r in chosen),
            agreement_matches=sum(r['agreement_matches'] for r in chosen),
            missing_reference_range=sum(not r['has_reference_range'] for r in chosen),
            with_range_mismatch=sum(r['range_bad_records']>0 for r in chosen))
    fields=list(output[0])
    for filename,chosen in [('validation_boundary_cases.csv',output),('low_boundary_cases.csv',[r for r in output if r['low_target']]),
        ('boundary_disputes.csv',[r for r in output if r['binary_state']!='strict_majority'])]:
        with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(chosen)
    result=dict(status='passed',scope='All1870 validation annotations only; low385/high1485; no test annotation analysis/training/relabeling',
        revision=manifest['revision'],verified_rating_files=len(verified),summary=summaries,
        source_sha256=dict(protocol=hashlib.sha256(protocol.read_bytes()).hexdigest(),
            rating_manifest=hashlib.sha256((SRC/'boundary_download_manifest.json').read_bytes()).hexdigest(),
            metadata=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            audit_script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        cases=output,rating_records=records,
        limitations=['Majority support is not adjudicated truth.','Rating files may be correlated; no independence assumption.',
            'No reference timing means identity-only records are excluded from strict vote counts, not excluded from the dataset.',
            'Validation audit is exploratory and does not establish train-label reliability or method improvement.'])
    (OUT/'boundary_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summaries,ensure_ascii=False,indent=2))
    for r in output:
        if r['binary_state']!='strict_majority':print(r['sample_id'],r['label'],r['binary_state'],r['vote_counts'],'range',r['has_reference_range'],r['range_bad_records'])

if __name__=='__main__':main()
