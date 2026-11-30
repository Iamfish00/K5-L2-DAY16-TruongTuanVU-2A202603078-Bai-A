"""Package three reviewed illustrations with verified Flickr attribution."""
import csv
import json
from pathlib import Path
import sys
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import digest, iou
# Reviewed case definitions belong to this experiment, not to the code.
CASES = json.loads((ROOT / "outputs/illustration_cases.json").read_text(encoding="utf-8"))


def main():
    metadata = json.loads((ROOT / "outputs/flickr_attribution.json").read_text(encoding="utf-8"))
    gt_path = ROOT / 'evidence/gt_review/annotations.json'
    gt = json.loads(gt_path.read_text(encoding='utf-8'))
    gt_items = {r['sample_id']:r for r in gt['images']}
    run = json.loads((ROOT/'outputs/gt_review/prelabels.json').read_text(encoding='utf-8'))
    assert run['gt_sha256'] == digest(gt_path), 'GT changed: rerun prelabel'
    checks = {r['sample_id']:r for r in csv.DictReader((ROOT/'evidence/gt_review/error_analysis.csv').open(encoding='utf-8'))}
    figures = ROOT / "submission/images"
    figures.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid, (fid, verified, count, missed, note) in CASES.items():
        info = metadata[fid]
        assert info["license"] == "CC BY 2.0"
        item = gt_items[sid]
        verified = checks[sid]['target_failure']
        count, missed = checks[sid]['small_people_gt'], checks[sid]['small_people_missed']
        original = Image.open(ROOT/item['image_path']).convert('RGB')
        boxes = item['boxes']
        predictions = [r['xyxy'] for r in run['predictions'][sid] if r['confidence'] >= 0.30]
        matched, used = set(), set()
        for overlap,g,p in sorted(((iou(gb,pb),g,p) for g,gb in enumerate(boxes) for p,pb in enumerate(predictions)),reverse=True):
            if overlap >= 0.50 and g not in matched and p not in used:
                matched.add(g); used.add(p)
        panels = [original.copy() for _ in range(4)]
        for b in boxes: ImageDraw.Draw(panels[1]).rectangle(b,outline='dodgerblue',width=2)
        for b in predictions:
            ImageDraw.Draw(panels[2]).rectangle(b,outline='lime',width=2)
            ImageDraw.Draw(panels[3]).rectangle(b,outline='lime',width=2)
        for index,b in enumerate(boxes):
            color = 'dodgerblue' if index in matched else 'red' if b[3]-b[1]<32 else 'orange'
            ImageDraw.Draw(panels[3]).rectangle(b,outline=color,width=2)
        width,height = original.size
        sheet = Image.new('RGB',(width*2,(height+28)*2),'#152237')
        draw = ImageDraw.Draw(sheet)
        titles = ['1. Original image', f'2. Reviewed GT: {len(boxes)} people; {count} small',
            f'3. YOLO pre-label: {len(predictions)} boxes (conf >= 0.30)', f'4. Comparison: {missed} small misses']
        for index,panel in enumerate(panels):
            x,y = (index%2)*width,(index//2)*(height+28)
            draw.text((x+6,y+7),titles[index],fill='white')
            sheet.paste(panel,(x,y+28))
        sheet.save(figures/(sid+'.jpg'),quality=92)
        rows.append(dict(sample_id=sid,verified=verified,small_people=count,missed_people=missed,
            figure=f"submission/images/{sid}.jpg", source_title=info["title"],
            author=info["author_name"], source_url=info["web_page"], license=info["license"],
            license_url=info["license_url"], changes="Four-panel original/GT/prelabel/comparison collage; boxes added; JPEG re-encoding",
            review_by="Comparison against locked reviewed GT and fresh predictions",
            review_date="2026-11-30", finding=note))
    with (ROOT / "evidence/illustrations.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    path=ROOT / "data_manifest.csv"
    with path.open(encoding="utf-8",newline="") as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; manifest=list(reader)
    for row in manifest:
        if row['sample_id'] == 'coco-000000342128':
            # Current Flickr terms differ from COCO's historical metadata.
            # Retain for local analysis only, never package the altered preview.
            row.update(license_ref='https://creativecommons.org/licenses/by-nc-nd/2.0/',
                share_allowed='no', approved_use='local noncommercial analysis only; no sharing of annotated derivative',
                rights_checked_on='2026-11-30', rights_checked_by='Current Flickr oEmbed differs from historical COCO license ID 4')
        if row["sample_id"] in CASES:
            info=metadata[CASES[row["sample_id"]][0]]
            row.update(rights_checked_on="2026-11-30",rights_checked_by="COCO metadata plus Flickr oEmbed; evidence/ATTRIBUTION.md",
                share_allowed="yes",approved_use="noncommercial educational lab; annotated illustration under CC BY 2.0 with attribution",
                transformations="original unchanged; shared four-panel GT/prelabel/comparison collage with boxes and JPEG re-encoding")
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(manifest)
    paragraphs=["# Ghi công ảnh minh họa", "",
        "Ba ảnh phái sinh trong `submission/images/` được chia sẻ cho bài học phi thương mại theo **CC BY 2.0**. Giữ ghi công này khi chia sẻ lại; phần khung vẽ bổ sung được cung cấp theo CC BY 2.0. Giấy phép ảnh không được áp dụng cho toàn bộ mã nguồn project.", "",
        "Metadata tác giả và giấy phép được đọc từ Flickr oEmbed ngày 2026-11-30, lưu tại `outputs/flickr_attribution.json`; ID ảnh Flickr đối chiếu với `flickr_url` trong nhãn COCO. Không tải ảnh mới từ Flickr: minh họa được tạo từ các ảnh COCO đã có trên máy.", "",
        "Thay đổi: ghép bốn ô từ cùng ảnh: ảnh gốc, GT rà soát, pre-label và đối chiếu. Xanh dương = GT; xanh lá = dự đoán conf >= 0.30; đỏ = người nhỏ bỏ sót; cam = người không nhỏ bỏ sót. Nhỏ được tính theo khung GT cao dưới 32 px trên ảnh gốc. Vẽ khung và mã hóa lại JPEG; tác giả ảnh không bảo chứng kết quả thử nghiệm.", ""]
    for row in rows:
        paragraphs += [f"## {row['sample_id']}", "",
            f"[{row['source_title']}]({row['source_url']}) — **{row['author']}**. [{row['license']}]({row['license_url']}).",
            f"![{row['sample_id']}](../submission/images/{row['sample_id']}.jpg)", ""]
    (ROOT / "evidence/ATTRIBUTION.md").write_text("\n".join(paragraphs),encoding="utf-8")
    print("Packaged 3 reviewed illustrations; attribution and manifest updated. No report modified.")


if __name__ == "__main__":
    main()
