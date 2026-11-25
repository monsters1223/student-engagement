"""Cross-check decode evidence and write candidate (not frozen) sample protocol."""
import csv,json,hashlib,io,zipfile,collections
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/daisee_audit/archive_v1'
OUT=ROOT/'data/daisee_audit/video_v2'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    report=json.loads((OUT/'report.json').read_text(encoding='utf-8'))
    assert report['status']=='complete'
    manifest=read(BASE/'manifest.csv');quality=read(OUT/'video_quality.csv')
    assert len(quality)==len(manifest)==len({r['zip_member'] for r in quality})
    assert [r['zip_member'] for r in quality]==[r['zip_member'] for r in manifest]
    prior={r['member']:r for r in read(BASE/'crc_and_hashes.csv')}
    for r in quality:
        if r['status']!='archive_read_failed':assert r['sha256']==prior[r['zip_member']]['sha256']
    archive=ROOT.parent/'DAiSEE.zip';digest=hashlib.sha256()
    with archive.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):digest.update(b)
    assert digest.hexdigest()==json.loads((BASE/'report.json').read_text(encoding='utf-8'))['archive_sha256']
    with zipfile.ZipFile(archive) as z:
        all_labels={Path(r['ClipID']).stem:r for r in csv.DictReader(io.StringIO(z.read('DAiSEE/Labels/AllLabels.csv').decode('utf-8-sig')))}
    empty_path=OUT/'avi_empty_packet_check.json'
    empty_records={r['sample_id']:r for r in json.loads(empty_path.read_text())['results']} if empty_path.exists() else {}
    for r in quality:
        r['has_alllabels']=int(r['sample_id'] in all_labels)
        r['alllabels_engagement']=all_labels.get(r['sample_id'],{}).get('Engagement','')
        r['candidate_primary_include']=int(r['has_label']=='1' and r['status']=='decoded_count_matches')
        r['candidate_primary_exclusion']='' if r['candidate_primary_include'] else ('video_quality_or_crc' if r['status']!='decoded_count_matches' else 'absent_split_csv_label')
        e=empty_records.get(r['sample_id'])
        explained=bool(e and e['nonempty_packets']==int(r['decoded_frames']) and e['packet_count']==int(r['declared_frames']) and e['empty_packets']>0)
        r['frame_difference_explained_by_empty_packets']=int(explained)
        r['candidate_retain_empty_packets_include']=int(r['has_label']=='1' and (r['status']=='decoded_count_matches' or explained))
    with (OUT/'candidate_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(quality[0]));w.writeheader();w.writerows(quality)
    counts={s:{str(c):sum(r['candidate_primary_include'] and r['split']==s and r['engagement']==str(c) for r in quality) for c in range(4)} for s in ['Train','Validation','Test']}
    readable=[r for r in quality if r['status']!='archive_read_failed']
    ds=[float(r['duration_seconds']) for r in readable if r.get('duration_seconds')]
    finding={'status':'verified','source_archive_unchanged':True,'rows':len(quality),'row_video_hashes_match_prior_crc_scan':True,
        'candidate_primary_counts':counts,'candidate_primary_total':sum(r['candidate_primary_include'] for r in quality),
        'candidate_retain_empty_packets_total':sum(r['candidate_retain_empty_packets_include'] for r in quality),
        'candidate_retain_empty_packets_by_split':dict(collections.Counter(r['split'] for r in quality if r['candidate_retain_empty_packets_include'])),
        'decoded_frame_count_divided_by_fps_min':min(ds),'decoded_frame_count_divided_by_fps_max':max(ds),'duration_counts':dict(collections.Counter(ds)),
        'decode_review_samples':[r['sample_id'] for r in quality if r['status']!='decoded_count_matches'],
        'unlabelled_in_any_available_csv':[r['sample_id'] for r in quality if r['has_label']=='0' and not r['has_alllabels']],
        'scope':'Primary-named candidate is strict count-match sensitivity subset, not a recommended replacement test set. Retain-empty-packets candidate preserves 31 flagged test samples. Durations from decoded count/FPS are not guaranteed timeline durations. No final protocol frozen.'}
    (OUT/'verification.json').write_text(json.dumps(finding,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in finding.items() if k not in ['unlabelled_in_any_available_csv','duration_counts']},ensure_ascii=False))

if __name__=='__main__':main()
