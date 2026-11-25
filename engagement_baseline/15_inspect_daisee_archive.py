"""Read-only DAiSEE archive inventory, labels, CRC and exact-byte duplicates."""
from pathlib import Path, PurePosixPath
import csv, io, json, zipfile, hashlib, itertools
from collections import Counter, defaultdict

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT.parent/'DAiSEE.zip'
OUT=ROOT/'data/daisee_audit/archive_v1'

def save_csv(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    issues=[];labels={};subjects=defaultdict(set);counts={};manifest=[];hashes=defaultdict(list)
    with zipfile.ZipFile(ARCHIVE) as z:
        members=z.infolist()
        duplicate_names=[k for k,v in Counter(i.filename for i in members).items() if v>1]
        videos=[i for i in members if PurePosixPath(i.filename).suffix.lower() in ('.avi','.mp4')]
        for split in ['Train','Validation','Test']:
            raw=z.read(f'DAiSEE/Labels/{split}Labels.csv').decode('utf-8-sig')
            rows=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(io.StringIO(raw))]
            counts[split]=dict(Counter(r['Engagement'] for r in rows))
            listed=[s.strip() for s in z.read(f'DAiSEE/DataSet/{split}.txt').decode().splitlines() if s.strip()]
            expected=[r['ClipID'] for r in rows]
            if Counter(listed)!=Counter(expected):issues.append({'kind':'split_txt_differs_from_labels','sample_id':split,'detail':json.dumps({'list_only':list((Counter(listed)-Counter(expected)).elements()),'label_only':list((Counter(expected)-Counter(listed)).elements())})})
            for r in rows:
                sid=PurePosixPath(r['ClipID']).stem
                if sid in labels:issues.append({'kind':'duplicate_label_id','sample_id':sid})
                labels[sid]={'split':split,**r}
                for key in ['Boredom','Engagement','Confusion','Frustration']:
                    if r[key] not in ['0','1','2','3']:issues.append({'kind':'invalid_label','sample_id':sid,'detail':key})
        allrows=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(io.StringIO(z.read('DAiSEE/Labels/AllLabels.csv').decode('utf-8-sig')))]
        allmap={PurePosixPath(r['ClipID']).stem:r for r in allrows}
        for sid,r in labels.items():
            if allmap.get(sid)!={k:v for k,v in r.items() if k!='split'}:issues.append({'kind':'all_labels_conflict','sample_id':sid})
        for sid in set(allmap)-set(labels):issues.append({'kind':'all_labels_extra','sample_id':sid})
        paths=defaultdict(list)
        for i in videos:paths[PurePosixPath(i.filename).stem].append(i)
        for sid in set(labels)-set(paths):issues.append({'kind':'missing_video','sample_id':sid})
        for sid,items in paths.items():
            if len(items)>1:issues.append({'kind':'multiple_videos_for_id','sample_id':sid})
            for i in items:
                p=PurePosixPath(i.filename);split=p.parts[2];person=p.parts[3];r=labels.get(sid)
                subjects[split].add(person)
                if not r:issues.append({'kind':'video_without_label','sample_id':sid})
                elif r['split']!=split:issues.append({'kind':'video_split_mismatch','sample_id':sid})
                manifest.append({'sample_id':sid,'zip_member':i.filename,'split':split,'subject_id':person,'engagement':r['Engagement'] if r else '', 'label_filename':r['ClipID'] if r else '', 'extension':p.suffix,'bytes':i.file_size,'has_label':int(r is not None)})
        print('Inventory:',len(videos),'videos;',len(labels),'label IDs. Streaming full CRC/hash scan.',flush=True)
        checks=[]
        for n,i in enumerate(x for x in members if not x.is_dir()):
            h=hashlib.sha256();error=''
            try:
                with z.open(i) as f:
                    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
            except Exception as exc:error=str(exc)
            checks.append({'member':i.filename,'crc_ok':not bool(error),'sha256':h.hexdigest() if not error else '', 'error':error})
            if error:issues.append({'kind':'crc_or_read_error','sample_id':i.filename,'detail':error})
            if PurePosixPath(i.filename).suffix.lower() in ('.avi','.mp4') and not error:hashes[h.hexdigest()].append(i.filename)
            if (n+1)%1000==0:print('Checked',n+1,'files',flush=True)
    digest=hashlib.sha256()
    with ARCHIVE.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):digest.update(b)
    report={'status':'archive_and_label_audit_complete','archive':str(ARCHIVE),'archive_bytes':ARCHIVE.stat().st_size,'archive_sha256':digest.hexdigest(),'video_count':len(videos),'split_label_count':len(labels),'all_label_rows':len(allrows),'engagement_counts':counts,'video_counts':dict(Counter(r['split'] for r in manifest)),'subject_counts':{k:len(v) for k,v in subjects.items()},'subject_overlap':{a+'__'+b:sorted(subjects[a]&subjects[b]) for a,b in itertools.combinations(subjects,2)},'duplicate_zip_names':duplicate_names,'issue_counts':dict(Counter(r['kind'] for r in issues)),'crc_files_checked':len(checks),'crc_failures':sum(not r['crc_ok'] for r in checks),'byte_identical_video_groups':[v for v in hashes.values() if len(v)>1],'limitations':['No video decoding or audio-stream examination performed. CRC success is not decoding validation.','Subject identity uses official directory IDs; real-world identity is not independently verified.','Stem matching permits AVI/MP4 naming differences; original filenames retained.']}
    save_csv('manifest.csv',manifest);save_csv('issues.csv',issues);save_csv('crc_and_hashes.csv',checks)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
