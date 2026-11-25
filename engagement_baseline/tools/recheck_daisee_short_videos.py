import json,zipfile,tempfile,struct
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/daisee_audit/video_v2'

def packet_count(data):
    counts={};empty={}
    def walk(start,end):
        p=start
        while p+8<=end:
            tag=data[p:p+4];size=struct.unpack_from('<I',data,p+4)[0];stop=p+8+size
            if stop>end:raise ValueError('Truncated container chunk')
            if tag==b'LIST' and data[p+8:p+12] in (b'movi',b'rec '):walk(p+12,stop)
            elif tag[:2].isdigit() and tag[2:] in (b'dc',b'db'):
                name=tag.decode();counts[name]=counts.get(name,0)+1
                if size==0:empty[name]=empty.get(name,0)+1
            p=stop+(size%2)
    walk(12,min(len(data),struct.unpack_from('<I',data,4)[0]+8))
    return counts,empty

def main():
    rows=[json.loads(x) for x in (OUT/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=[r for r in rows if r['status']=='decode_review_required']
    result=[];empty_results=[];cv2.setNumThreads(1)
    with zipfile.ZipFile(ROOT.parent/'DAiSEE.zip') as z,tempfile.TemporaryDirectory(dir=OUT/'tmp') as tmp:
        for r in rows:
            data=z.read(r['zip_member']);p=Path(tmp)/'review.avi';p.write_bytes(data)
            cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG);n=0
            try:
                while True:
                    ok,frame=cap.read()
                    if not ok:break
                    assert frame is not None and frame.shape==(480,640,3)
                    n+=1
            finally:cap.release()
            assert n==r['decoded_frames']
            packets,empty=packet_count(data)
            result.append({'sample_id':r['sample_id'],'split':r['split'],'has_split_label':r['has_label'],'declared_frames':r['declared_frames'],'first_pass_decoded':r['decoded_frames'],'independent_read_frames':n,'container_video_packets':packets})
            empty_results.append({'sample_id':r['sample_id'],'packet_count':sum(packets.values()),'empty_packets':sum(empty.values()),'nonempty_packets':sum(packets.values())-sum(empty.values()),'decoded_frames':n})
    (OUT/'short_video_recheck.json').write_text(json.dumps({'status':'complete','results':result},indent=2),encoding='utf-8')
    (OUT/'avi_empty_packet_check.json').write_text(json.dumps({'results':empty_results},indent=2),encoding='utf-8')
    from collections import Counter
    print('Rechecked',len(result),'patterns',Counter((r['independent_read_frames'],tuple(r['container_video_packets'].items())) for r in result))

if __name__=='__main__':main()
