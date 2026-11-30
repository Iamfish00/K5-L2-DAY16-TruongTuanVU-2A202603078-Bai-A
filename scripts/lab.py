"""Day 16 A: python scripts/lab.py prepare | predict | select | verify."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fiftyone/coco-2017/validation"
OUT = ROOT / "outputs"
CONFIG = ROOT / "configs/lab.json"
EV = ROOT / "evidence"
SEED, K = 16, 20
SAMPLE_COUNT, DEV_COUNT = 500, 100


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    data = path.read_bytes()
    if path.suffix.lower() == ".json":
        # Existing locks use CRLF; normalize JSON newlines without changing binary checksums.
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest()


def prepare():
    if (OUT / "selection.json").exists():
        raise RuntimeError("Selection already locked. Keep this run intact; use a separate folder for a new experiment.")
    raw = read(DATA / "labels.json")
    licenses = {x["id"]: x for x in raw["licenses"]}
    images = {x["file_name"]: x for x in raw["images"]}
    paths = sorted((DATA / "data").glob("*.jpg"))
    if len(paths) != SAMPLE_COUNT:
        raise RuntimeError(f"Expected {SAMPLE_COUNT} downloaded images, found {len(paths)}")
    # Metadata screening only: never inspect annotations to determine splits.
    eligible = [p for p in paths if images[p.name].get("license") in (1, 2, 4, 5)]
    random.Random(SEED).shuffle(eligible)
    prior_path = ROOT / "evidence/prior_split_100.json"
    prior_ids = {r['sample_id'] for r in read(prior_path)} if prior_path.exists() else set()
    # Previously examined images cannot enter the new unlabeled pool.
    previous = [p for p in eligible if "coco-"+p.stem in prior_ids]
    fresh = [p for p in eligible if "coco-"+p.stem not in prior_ids]
    dev_paths = previous + fresh[:max(0, DEV_COUNT-len(previous))]
    if len(dev_paths) != DEV_COUNT:
        raise RuntimeError("Cannot form dev set without reusing prior images in the pool")
    dev = {p.name for p in dev_paths}
    pool = {p.name for p in eligible if p.name not in dev}
    if len(pool) < K:
        raise RuntimeError("Pool is smaller than K")
    rows, split = [], []
    today = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).date().isoformat()
    for path in paths:
        im = images[path.name]
        lic = licenses.get(im.get("license"), {})
        role = "dev" if path.name in dev else "pool" if path.name in pool else "excluded"
        sample = "coco-" + path.stem
        rows.append(dict(sample_id=sample, source_name="COCO 2017 validation",
            source_url=im.get("coco_url", ""), source_version="2017", source_item_id=im["id"],
            access_date=today, license_ref=lic.get("url", ""),
            rights_status="allowed" if role != "excluded" else "review",
            approved_use="local noncommercial educational experiment; metadata screening only" if role != "excluded" else "pending rights review",
            rights_checked_on=today, rights_checked_by="automated-license-metadata-screen; human review pending",
            share_allowed="review", transformations="none", checksum=digest(path), role=role, group_id="unknown"))
        split.append(dict(sample_id=sample, image_id=im["id"], path=str(path.relative_to(ROOT)), role=role))
    table(ROOT / "data_manifest.csv", rows)
    save(OUT / "split.json", split)
    save(CONFIG, dict(seed=SEED, k=K, sample_count=SAMPLE_COUNT, dev_count=DEV_COUNT,
        prior_run_sample_ids=sorted(prior_ids), model="yolov8n.pt", imgsz=640,
        confidence=0.30, probe_confidence=0.05, nms_iou=0.70, match_iou=0.50,
        small_height=32, scoring="sum(1-confidence) for person boxes with original height <32 and confidence <0.30; ties by sample_id"))
    print(f"Downloaded={len(paths)}; dev={len(dev)}; pool={len(pool)}; excluded={len(paths)-len(eligible)}")
    print("Rights screening uses supplied metadata only. Review attribution and sharing rights before publishing images.")


def predict():
    if (OUT / "selection.json").exists():
        raise RuntimeError("Selection locked: do not overwrite predictions after verification")
    from ultralytics import YOLO
    cfg, split = read(CONFIG), read(OUT / "split.json")
    model = YOLO(cfg["model"])
    predictions = {}
    usable = [r for r in split if r["role"] != "excluded"]
    for i, row in enumerate(usable, 1):
        result = model.predict(str(ROOT / row["path"]), conf=cfg["probe_confidence"],
            iou=cfg["nms_iou"], imgsz=cfg["imgsz"], classes=[0], device="cpu", verbose=False)[0]
        predictions[row["sample_id"]] = [dict(xyxy=b, confidence=c)
            for b, c in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist())]
        print(f"[{i}/{len(usable)}] {row['sample_id']}", flush=True)
    save(OUT / "predictions.json", predictions)
    save(OUT / "environment.json", {"python":sys.version,
        "packages":{p:importlib.metadata.version(p) for p in ("ultralytics", "torch", "Pillow")},
        "model_sha256":digest(Path(cfg["model"]))})


def select():
    if (OUT / "selection.json").exists():
        print("Selection already locked; keeping it unchanged.")
        return
    cfg, split, preds = read(CONFIG), read(OUT / "split.json"), read(OUT / "predictions.json")
    pool = sorted(r["sample_id"] for r in split if r["role"] == "pool")
    def score(sid):
        return sum(1-b["confidence"] for b in preds[sid]
            if b["xyxy"][3]-b["xyxy"][1] < cfg["small_height"] and b["confidence"] < cfg["confidence"])
    scores = {sid:score(sid) for sid in pool}
    locked = dict(baseline=random.Random(cfg["seed"]).sample(pool, cfg["k"]),
        proposed=sorted(pool, key=lambda sid:(-scores[sid], sid))[:cfg["k"]],
        scores=scores, config_sha256=digest(CONFIG),
        split_sha256=digest(OUT / "split.json"), predictions_sha256=digest(OUT / "predictions.json"))
    save(OUT / "selection.json", locked)
    print("Locked two lists of", cfg["k"], "images. Ground-truth boxes were not used for ranking.")
    print("Images with positive score:", sum(v > 0 for v in scores.values()))


def iou(a, b):
    intersection = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 0


def verify():
    from PIL import Image, ImageDraw
    cfg, split, preds, locked = (read(CONFIG if n == "config.json" else OUT / n) for n in ("config.json", "split.json", "predictions.json", "selection.json"))
    for name in ("config", "split", "predictions"):
        if digest(CONFIG if name == "config" else OUT / (name+".json")) != locked[name+"_sha256"]:
            raise RuntimeError(name+" changed after selection")
    # Only this stage reads target annotations after selection has been persisted.
    raw = read(DATA / "labels.json")
    byid = {r["sample_id"]:r for r in split}
    annotations = {}
    for ann in raw["annotations"]:
        if ann["category_id"] == 1 and not ann.get("iscrowd", 0) and ann["bbox"][3] > 0:
            x,y,w,h = ann["bbox"]
            annotations.setdefault(ann["image_id"], []).append([x,y,x+w,y+h])
    all_selected = sorted(set(locked["baseline"]+locked["proposed"]))
    checks = {}
    preview = OUT / "local_previews"
    preview.mkdir(exist_ok=True)
    for sid in all_selected:
        row = byid[sid]
        detections = [b["xyxy"] for b in preds[sid] if b["confidence"] >= cfg["confidence"]]
        targets = annotations.get(row["image_id"], [])
        # One-to-one greedy matching, highest IoU first.
        pairs = sorted(((iou(gt,p),g,d) for g,gt in enumerate(targets) for d,p in enumerate(detections)), reverse=True)
        matched_gt, matched_det = set(), set()
        for overlap,g,d in pairs:
            if overlap >= cfg["match_iou"] and g not in matched_gt and d not in matched_det:
                matched_gt.add(g); matched_det.add(d)
        small = [gt for gt in targets if gt[3]-gt[1] < cfg["small_height"]]
        missed = [gt for g,gt in enumerate(targets) if g not in matched_gt and gt[3]-gt[1] < cfg["small_height"]]
        checks[sid] = dict(verified=bool(missed), small_people=len(small), missed_people=len(missed))
        image = Image.open(ROOT / row["path"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        for box in detections: draw.rectangle(box, outline="lime", width=2)
        for box in small: draw.rectangle(box, outline="blue", width=2)
        for box in missed: draw.rectangle(box, outline="red", width=3)
        image.save(preview / (sid+".jpg"))
    save(OUT / "verification.json", checks)
    evidence, results = [], []
    for method in ("baseline", "proposed"):
        ids = locked[method]
        found = sum(checks[s]["verified"] for s in ids)
        results.append(dict(method=method, verified=found, selected=len(ids), rate=found/len(ids)))
        for rank,sid in enumerate(ids,1):
            evidence.append(dict(method=method,rank=rank,sample_id=sid,
                verified=str(checks[sid]["verified"]).lower(),reference=f"outputs/verification.json#{sid}"))
    table(EV / "selected.csv", evidence)
    table(EV / "results.csv", results)
    delta = 100*(results[1]["rate"]-results[0]["rate"])
    save(OUT / "summary.json", dict(results=results, difference_percentage_points=delta))
    submission = read(ROOT / "submission.json")
    submission.setdefault("status", "partial")
    submission["protocol"].update(pool=f"COCO 2017 validation; {sum(r['role']=='pool' for r in split)} eligible images; outputs/split.json",
        evaluation_unit="image", baseline=dict(name="Random sample without replacement",seed=SEED),
        proposed=dict(name=cfg["scoring"],seed=None),
        split_rule="100 dev including all eligible prior-run images; remaining eligible fresh images pool; seed 16; image-level split; related scenes unknown",
        verification_rule="YOLOv8n pretrained COCO; CPU; imgsz=640; confidence=0.30; NMS IoU=0.70; one-to-one matching IoU>=0.50; ignore crowd; verify only after locking selection",
        k=K, target_failure="At least one non-crowd COCO person box with original height <32 px unmatched to a person prediction")
    save(ROOT / "submission.json", submission)
    print(json.dumps(dict(results=results,difference_percentage_points=delta),indent=2))
    print("Summary: outputs/summary.json. README.md was not modified.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","predict","select","verify"])
    args=parser.parse_args()
    globals()[args.stage]()
