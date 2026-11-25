"""Stream ZIP members into bounded temporary files, decode frames, inspect tracks."""
import csv,hashlib,json,struct,time,zipfile,tempfile,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import cv2
import threading
LOCAL=threading.local()

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT.parent/'DAiSEE.zip'
OUT=ROOT/'data/daisee_audit/video_v2'

def audio_tracks(data,ext):
    tracks=[]
    if ext=='.avi':
        if data[:4]!=b'RIFF' or data[8:12]!=b'AVI ':raise ValueError('Invalid AVI signature')
        def walk(start,end):
            pos=start
            while pos+8<=end:
                tag=data[pos:pos+4];size=int.from_bytes(data[pos+4:pos+8],'little');stop=pos+8+size
                if stop>end:raise ValueError('Truncated RIFF chunk')
                if tag==b'LIST' and data[pos+8:pos+12] in (b'hdrl',b'strl'):walk(pos+12,stop)
                elif tag==b'strh':tracks.append(data[pos+8:pos+12].decode('ascii',errors='replace'))
                pos=stop+(size%2)
        walk(12,min(len(data),int.from_bytes(data[4:8],'little')+8))
        if not tracks:raise ValueError('No AVI stream headers')
        return sum(x=='auds' for x in tracks)
    def boxes(start,end):
        pos=start
        while pos+8<=end:
            size=int.from_bytes(data[pos:pos+4],'big');tag=data[pos+4:pos+8];head=8
            if size==1:size=int.from_bytes(data[pos+8:pos+16],'big');head=16
            if size==0:size=end-pos
            if size<head or pos+size>end:raise ValueError('Invalid MP4 box size')
            if tag in (b'moov',b'trak',b'mdia'):boxes(pos+head,pos+size)
            elif tag==b'hdlr':tracks.append(data[pos+head+8:pos+head+12].decode('ascii',errors='replace'))
            pos+=size
    boxes(0,len(data))
    if not tracks:raise ValueError('No MP4 handlers')
    return sum(x=='soun' for x in tracks)

def check(row):
    result=dict(row);result.update(status='pending',error='')
    try:
        if not hasattr(LOCAL,'archive'):LOCAL.archive=zipfile.ZipFile(ARCHIVE)
        data=LOCAL.archive.read(row['zip_member'])
    except Exception as exc:
        result.update(status='archive_read_failed',error=str(exc));return result
    result['sha256']=hashlib.sha256(data).hexdigest()
    try:result['audio_streams']=audio_tracks(data,row['extension'])
    except Exception as exc:result['audio_streams']='unknown';result['audio_probe_error']=str(exc)
    with tempfile.TemporaryDirectory(dir=OUT/'tmp') as tmp:
        path=Path(tmp)/('clip'+row['extension']);path.write_bytes(data)
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
        try:
            if not cap.isOpened():raise ValueError('Cannot open video')
            result.update(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),fps=cap.get(cv2.CAP_PROP_FPS),declared_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            count=0;first_ok=False;last_ok=False;first_shape=None
            while cap.grab():
                count+=1
                if count==1:
                    first_ok,frame=cap.retrieve();first_shape=list(frame.shape) if first_ok else None
                # retrieve each final declared frame; all grabs run FFmpeg decode.
                if count==result['declared_frames']:
                    last_ok,frame=cap.retrieve()
            result.update(decoded_frames=count,first_frame_ok=first_ok,last_declared_frame_ok=last_ok,first_frame_shape=json.dumps(first_shape),duration_seconds=count/result['fps'] if result['fps']>0 else None)
            result['status']='decoded_count_matches' if count>0 and first_ok and count==result['declared_frames'] and last_ok else 'decode_review_required'
        finally:cap.release()
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'tmp').mkdir(exist_ok=True)
    manifest=ROOT/'data/daisee_audit/archive_v1/manifest.csv'
    rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig',newline='')))
    provenance={'archive_size':ARCHIVE.stat().st_size,'archive_mtime_ns':ARCHIVE.stat().st_mtime_ns,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'opencv':cv2.__version__,'workers':4}
    source=OUT/'source.json'
    if source.exists():assert json.loads(source.read_text())==provenance,'Stale output; use a new version'
    else:source.write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    log=OUT/'results.jsonl'
    done={}
    if log.exists():
        for line in log.read_text(encoding='utf-8').splitlines():
            r=json.loads(line);done[r['zip_member']]=r
    start=time.monotonic();completed=0;cv2.setNumThreads(1)
    with log.open('a',encoding='utf-8') as f,ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(check,r) for r in rows if r['zip_member'] not in done]
        for future in as_completed(futures):
            r=future.result();done[r['zip_member']]=r;f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();completed+=1
            if completed%100==0:print(f'{len(done)}/{len(rows)}; new={completed}; elapsed={time.monotonic()-start:.0f}s',flush=True)
    result=[done[r['zip_member']] for r in rows]
    with (OUT/'video_quality.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in result for k in r)));w.writeheader();w.writerows(result)
    from collections import Counter
    report={'status':'complete','videos':len(result),'statuses':dict(Counter(r['status'] for r in result)),'audio_stream_counts':dict(Counter(str(r.get('audio_streams','not_read')) for r in result)),'resolutions':dict(Counter(str((r.get('width'),r.get('height'))) for r in result)),'fps':dict(Counter(str(r.get('fps')) for r in result)), 'limits':['Frame count agreement does not prove perceptual quality; FFmpeg may conceal bitstream errors.','Track declarations do not establish speech content, speaker identity or silence.','Corrupt ZIP member is not extracted or repaired.']}
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
