"""Validate the technical evidence without downloading or running the model."""
import csv
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))
from lab import digest


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def csvrows(name):
    with (ROOT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def require(condition,message):
    if not condition:
        raise ValueError(message)


def main():
    cfg,split,selection,predictions,verification=(read("configs/lab.json" if name=="config" else "outputs/"+name+".json")
        for name in ("config","split","selection","predictions","verification"))
    manifest=csvrows("data_manifest.csv")
    samples={r["sample_id"]:r for r in manifest}
    pool=sorted(r["sample_id"] for r in split if r["role"]=="pool")
    require(len(samples)==len(split)==cfg['sample_count'],"Unexpected manifest sample count")
    require(sum(r['role']=='dev' for r in split)==cfg['dev_count'],"Wrong dev size")
    require(not set(pool).intersection(cfg.get('prior_run_sample_ids',[])),"Prior-run images leaked into new pool")
    require(all(samples[r['sample_id']]['role']==r['role'] for r in split),"Manifest split mismatch")
    for name in ("config","split","predictions"):
        actual=digest(ROOT/"configs/lab.json" if name=="config" else ROOT/"outputs"/(name+".json"))
        require(actual==selection[name+"_sha256"],name+" changed after selection")
    require(selection["baseline"]==random.Random(cfg["seed"]).sample(pool,cfg["k"]),"Baseline not reproducible")
    scores={sid:sum(1-b['confidence'] for b in predictions[sid]
        if b['xyxy'][3]-b['xyxy'][1]<cfg['small_height'] and b['confidence']<cfg['confidence']) for sid in pool}
    require(scores==selection['scores'],"Score mismatch")
    require(selection['proposed']==sorted(pool,key=lambda sid:(-scores[sid],sid))[:cfg['k']],"Ranking mismatch")
    selected=csvrows("evidence/selected.csv")
    results=csvrows("evidence/results.csv")
    for method in ('baseline','proposed'):
        rows=[r for r in selected if r['method']==method]
        require(len(rows)==cfg['k'],"Wrong K")
        require([int(r['rank']) for r in rows]==list(range(1,cfg['k']+1)),"Invalid ranks")
        require([r['sample_id'] for r in rows]==selection[method],"Selection CSV mismatch")
        for row in rows:
            sid=row['sample_id']
            require(sid in pool and samples[sid]['rights_status']=='allowed',"Selected sample ineligible")
            require(row['verified']==str(verification[sid]['verified']).lower(),"Verification mismatch")
            require((ROOT/row['reference'].split('#')[0]).exists(),"Missing reference")
        result=next(r for r in results if r['method']==method)
        count=sum(verification[r['sample_id']]['verified'] for r in rows)
        require(int(result['verified'])==count and int(result['selected'])==cfg['k'],"Result mismatch")
        require(float(result['rate'])==count/cfg['k'],"Rate mismatch")
    illustrations=csvrows("evidence/illustrations.csv")
    require(len(illustrations)>=3,"Need at least 3 illustrations")
    for r in illustrations:
        require((ROOT/r['figure']).is_file(),"Missing illustration")
        require(samples[r['sample_id']]['share_allowed']=='yes',"Sharing not recorded")
        require(bool(r['author'] and r['source_url'] and r['license_url']),"Missing attribution")
    gt_check=None
    if (ROOT/'evidence/gt_review/annotations.json').exists():
        from gt_pipeline import validate
        gt=read('evidence/gt_review/annotations.json');validate(gt)
        ids={r['sample_id'] for r in gt['images']}
        selected_ids=set(selection['baseline'])|set(selection['proposed'])
        require(selected_ids<=ids,'GT does not cover all selected images')
        prelabels=read('outputs/gt_review/prelabels.json')
        current_hash=digest(ROOT/'evidence/gt_review/annotations.json')
        require(prelabels['gt_sha256']==current_hash,'GT differs from fresh prelabel lock')
        require(read('outputs/gt_review/gt_lock.json')['sha256']==current_hash,'GT lock mismatch')
        supplemental=csvrows('evidence/gt_review/reviewed_selected.csv')
        require(len(supplemental)==2*cfg['k'],'Incomplete GT comparison')
        analysis={r['sample_id']:r for r in csvrows('evidence/gt_review/error_analysis.csv')}
        for method in ('baseline','proposed'):
            rows=[r for r in supplemental if r['method']==method]
            require([r['sample_id'] for r in rows]==selection[method],'GT comparison selection mismatch')
            require(all(r['verified']==analysis[r['sample_id']]['target_failure'] for r in rows),'GT comparison flags mismatch')
        gt_check=dict(images=len(ids),selected_images=len(selected_ids),
            named_approvals=sum(r['status']=='approved' for r in gt['images']),
            visual_reviews=sum(r['status']=='reviewed' for r in gt['images']))
    # Source files are optional on a reviewer's machine; verify hashes if present.
    checked=0
    for row in split:
        path=ROOT/row['path']
        if path.exists():
            require(digest(path)==samples[row['sample_id']]['checksum'],"Image checksum mismatch")
            checked+=1
    report=dict(status='passed',samples=len(split),dev=sum(r['role']=='dev' for r in split),pool=len(pool),
        supplemental_gt=gt_check,
        excluded=sum(r['role']=='excluded' for r in split),selected_rows=len(selected),
        illustrations=len(illustrations),local_image_checksums_checked=checked,
        checks=['locked JSON hashes','random baseline seed','proposed scores and ranking','manifest roles and eligibility',
            'CSV ranks and references','verification and rates','illustrations and attribution','available source image checksums'],
        scope='Technical consistency only; does not certify a student demo, contributions, scientific independence, or report completion')
    (ROOT/'evidence/technical_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
