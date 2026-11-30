"""Local GT review: serve, evaluate --draft, or prelabel after approval."""
import argparse
import csv
from lab import digest
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / 'evidence/gt_review/annotations.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def gt_hash():
    return digest(GT)


def validate(data):
    expected = {r['sample_id']:r for r in read(ROOT/'outputs/split.json')}
    seen=set()
    for item in data['images']:
        sid=item['sample_id']
        if sid in seen or sid not in expected or item['image_path']!=expected[sid]['path']:
            raise ValueError('Invalid sample or image path')
        seen.add(sid)
        if item['status'] not in ('draft','reviewed','approved') or item['difficulty'] not in ('easy','hard'):
            raise ValueError('Invalid review state')
        if item['status']=='approved' and not item['reviewer'].strip():
            raise ValueError('Reviewer name is required to approve')
        for box in item['boxes']:
            if len(box)!=4 or not all(isinstance(x,(int,float)) for x in box):
                raise ValueError('Boxes must be numeric xyxy')
            x1,y1,x2,y2=box
            if not (0<=x1<x2<=item['width'] and 0<=y1<y2<=item['height']):
                raise ValueError('Box outside image or zero-sized')
    if seen != set(data.get('expected_sample_ids',[])):
        raise ValueError('Keep the full selected review set; reload the page before saving')


def prelabel(allow_reviewed=False):
    data=read(GT);validate(data)
    accepted = ('approved','reviewed') if allow_reviewed else ('approved',)
    if any(r['status'] not in accepted for r in data['images']):
        raise ValueError('GT needs approval; --allow-reviewed explicitly permits visually reviewed labels without student approval')
    from ultralytics import YOLO
    cfg=read(ROOT/'configs/lab.json')
    frozen_hash=gt_hash()
    save(ROOT/'outputs/gt_review/gt_lock.json',dict(sha256=frozen_hash,
        note='Locked reviewed subset before this fresh inference; original experiment remains separate'))
    model=YOLO(str(ROOT/cfg['model']))
    predictions={}
    for row in data['images']:
        result=model.predict(str(ROOT/row['image_path']),conf=cfg['probe_confidence'],
            iou=cfg['nms_iou'],imgsz=cfg['imgsz'],classes=[0],device='cpu',verbose=False)[0]
        predictions[row['sample_id']]=[dict(xyxy=b,confidence=c) for b,c in
            zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist())]
    if gt_hash()!=frozen_hash:
        raise ValueError('GT changed during inference; rerun after locking')
    save(ROOT/'outputs/gt_review/prelabels.json',dict(gt_sha256=frozen_hash,predictions=predictions))
    print('Fresh prelabels saved against locked GT; review states remain unchanged.')


def evaluate(draft=False, allow_reviewed=False):
    from lab import iou
    from PIL import Image,ImageDraw
    data=read(GT);validate(data)
    cfg=read(ROOT/'configs/lab.json')
    if draft:
        predictions=read(ROOT/'outputs/predictions.json')
    else:
        accepted = ('approved','reviewed') if allow_reviewed else ('approved',)
        if any(r['status'] not in accepted for r in data['images']):
            raise ValueError('GT not approved. Use --draft only for a clearly marked preview.')
        run=read(ROOT/'outputs/gt_review/prelabels.json')
        if run['gt_sha256']!=gt_hash():
            raise ValueError('GT changed after prelabel; rerun prelabel')
        predictions=run['predictions']
    rows=[]
    previews=ROOT/'data/gt_review_previews';previews.mkdir(exist_ok=True)
    for item in data['images']:
        sid=item['sample_id'];boxes=item['boxes']
        detected=[r['xyxy'] for r in predictions[sid] if r['confidence']>=cfg['confidence']]
        matched_gt,matched_pred=set(),set()
        for overlap,g,p in sorted(((iou(gb,pb),g,p) for g,gb in enumerate(boxes)
            for p,pb in enumerate(detected)),reverse=True):
            if overlap>=cfg['match_iou'] and g not in matched_gt and p not in matched_pred:
                matched_gt.add(g);matched_pred.add(p)
        small={i for i,b in enumerate(boxes) if b[3]-b[1]<cfg['small_height']}
        missed=set(range(len(boxes)))-matched_gt
        small_missed=small & missed
        image=Image.open(ROOT/item['image_path']).convert('RGB');draw=ImageDraw.Draw(image)
        for b in detected:draw.rectangle(b,outline='lime',width=2)
        for i,b in enumerate(boxes):draw.rectangle(b,outline='red' if i in missed else 'blue',width=2)
        image.save(previews/(sid+'.jpg'))
        rows.append(dict(sample_id=sid,difficulty=item['difficulty'],gt_status=item['status'],
            reviewer=item['reviewer'],reviewer_student_id=item.get('reviewer_student_id',''),review_note=item['review_note'],
            review_flags='; '.join(item.get('review_flags',[])),
            annotation_origin=item['origin'],people_gt=len(boxes),people_detected=len(matched_gt),people_missed=len(missed),
            small_people_gt=len(small),small_people_missed=len(small_missed),
            target_failure=str(bool(small_missed)).lower(),conditions=item['condition_note'],
            analysis='small/distant is a plausible contributor; causal test not performed' if small_missed else
                'no target-small miss under these boxes; inspect person-level and label-boundary discrepancies',
            preview=str((previews/(sid+'.jpg')).relative_to(ROOT))))
    prefix='draft_' if draft else ''
    output=ROOT/'evidence/gt_review'/f'{prefix}error_analysis.csv'
    with output.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(ROOT/'evidence/gt_review'/f'{prefix}summary.json',dict(mode='draft, not final GT' if draft else 'reviewed GT; approval states retained per image',
        gt_sha256=gt_hash(),images=len(rows),approved=sum(r['gt_status']=='approved' for r in rows),
        visually_reviewed=sum(r['gt_status']=='reviewed' for r in rows),
        easy_images=sum(r['difficulty']=='easy' for r in rows),hard_images=sum(r['difficulty']=='hard' for r in rows),
        small_people=sum(r['small_people_gt'] for r in rows),small_missed=sum(r['small_people_missed'] for r in rows),
        note='Post-hoc review; inherited annotations and uncertainty retained; original COCO evaluation remains separate'))
    selection=read(ROOT/'outputs/selection.json')
    byid={r['sample_id']:r for r in rows}
    required=set(selection['baseline'])|set(selection['proposed'])
    if required <= byid.keys():
        comparison=[]; selected_rows=[]
        for method in ('baseline','proposed'):
            ids=selection[method];count=sum(byid[s]['target_failure']=='true' for s in ids)
            comparison.append(dict(method=method,verified=count,selected=len(ids),rate=count/len(ids)))
            for rank,sid in enumerate(ids,1):
                selected_rows.append(dict(method=method,rank=rank,sample_id=sid,
                    verified=byid[sid]['target_failure'],gt_status=byid[sid]['gt_status'],
                    reference=f'evidence/gt_review/{prefix}error_analysis.csv#{sid}'))
        for name,records in [('results',comparison),('selected',selected_rows)]:
            with (ROOT/'evidence/gt_review'/f'{prefix}reviewed_{name}.csv').open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print('Wrote',output.relative_to(ROOT))


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/':
            content=(ROOT/'scripts/gt_review.html').read_bytes();kind='text/html; charset=utf-8'
        elif path=='/api/gt':
            content=GT.read_bytes();kind='application/json; charset=utf-8'
        elif path.startswith('/image/'):
            sid=path.rsplit('/',1)[-1]
            row=next((r for r in read(GT)['images'] if r['sample_id']==sid),None)
            if row is None:self.send_error(404);return
            content=(ROOT/row['image_path']).read_bytes();kind='image/jpeg'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(content)

    def do_POST(self):
        if self.path!='/api/gt':self.send_error(404);return
        if self.headers.get('Origin') not in (None,'http://127.0.0.1:8876'):
            self.send_error(403);return
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=1000000:raise ValueError('Invalid payload size')
            data=json.loads(self.rfile.read(size));validate(data)
            # Preserve provenance and protected image metadata from the server.
            old=read(GT); allowed=('boxes','difficulty','status','reviewer','review_note','condition_note','observations')
            incoming={r['sample_id']:r for r in data['images']}
            for item in old['images']:
                for key in allowed:item[key]=incoming[item['sample_id']][key]
            validate(old);save(GT,old)
            self.send_response(200);self.end_headers();self.wfile.write(b'{"saved":true}')
        except (ValueError,KeyError,TypeError) as error:
            self.send_error(400,str(error))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['serve','prelabel','evaluate'])
    parser.add_argument('--draft',action='store_true')
    parser.add_argument('--allow-reviewed',action='store_true');args=parser.parse_args()
    if args.stage=='serve':
        print('Open http://127.0.0.1:8876 ; Ctrl+C to stop',flush=True)
        ThreadingHTTPServer(('127.0.0.1',8876),Handler).serve_forever()
    elif args.stage=='prelabel':prelabel(args.allow_reviewed)
    else:evaluate(args.draft,args.allow_reviewed)
