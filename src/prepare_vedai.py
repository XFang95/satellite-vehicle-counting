#!/usr/bin/env python3
"""Convert VEDAI (256x256 crops, VOC xml) -> YOLO detection format with a
stratified re-split, and write dataset stats.

Class space kept = vehicle types relevant to emission modelling.
plane/boat/other/motorcycle (30 instances total) are dropped as background.
"""
import glob, json, os, random, shutil, sys, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
SRC = str(C.RAW)
DST = str(C.DS)
CLASSES = C.CLASSES
DROP = {"boat", "plane", "other", "motorcycle"}
SEED = 0
VAL_FRAC = 0.2

def parse(xml_path):
    root = ET.parse(xml_path).getroot()
    objs, dropped = [], 0
    for o in root.findall("object"):
        cls = " ".join(o.find("name").text.split())
        if cls in DROP:
            dropped += 1
            continue
        if cls not in CLASSES:
            raise ValueError(f"unknown class {cls!r} in {xml_path}")
        bb = o.find("bndbox")
        objs.append((CLASSES.index(cls), *[float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]))
    return objs, dropped

def main():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    for s in ("train", "val"):
        os.makedirs(f"{DST}/images/{s}")
        os.makedirs(f"{DST}/labels/{s}")

    # pool both supplied splits, key on image id
    records = {}
    for split in ("train", "val"):
        for x in glob.glob(f"{SRC}/{split}/boxes/*.xml"):
            img_id = os.path.splitext(os.path.basename(x))[0]
            objs, dropped = parse(x)
            img = f"{SRC}/{split}/im/{img_id}.jpg"
            if img_id in records:  # supplied val/train splits leak: 60 exact duplicates
                stats_dupes = globals().setdefault("_dupes", set())
                stats_dupes.add(img_id)
                continue
            records[img_id] = {"img": img, "objs": objs, "dropped": dropped}

    # stratify on the rarest class present in the image
    by_stratum = defaultdict(list)
    for img_id, r in records.items():
        if r["objs"]:
            present = sorted({c for c, *_ in r["objs"]})
            by_stratum["+".join(map(str, present))].append(img_id)
        else:
            by_stratum["empty"].append(img_id)

    rng = random.Random(SEED)
    split_of = {}
    for k, ids in by_stratum.items():
        ids.sort(); rng.shuffle(ids)
        n_val = max(1, round(len(ids) * VAL_FRAC)) if len(ids) >= 5 else max(0, round(len(ids) * VAL_FRAC))
        for i, img_id in enumerate(ids):
            split_of[img_id] = "val" if i < n_val else "train"

    stats = {"classes": CLASSES, "dropped_objects": 0,
             "dropped_duplicate_images": len(globals().pop("_dupes", ())), "per_split": {}}
    for img_id, r in records.items():
        s = split_of[img_id]
        W, H = Image.open(r["img"]).size
        lines = []
        for c, x1, y1, x2, y2 in r["objs"]:
            x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{c} {((x1+x2)/2)/W:.6f} {((y1+y2)/2)/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        shutil.copy(r["img"], f"{DST}/images/{s}/{img_id}.jpg")
        with open(f"{DST}/labels/{s}/{img_id}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        stats["dropped_objects"] += r["dropped"]

    for s in ("train", "val"):
        cnt = Counter()
        n_img = 0
        for p in glob.glob(f"{DST}/labels/{s}/*.txt"):
            n_img += 1
            for line in open(p):
                if line.strip():
                    cnt[CLASSES[int(line.split()[0])]] += 1
        stats["per_split"][s] = {"images": n_img, "boxes": dict(cnt), "total_boxes": sum(cnt.values())}

    with open(f"{DST}/../vedai_yolo_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    with open(f"{DST}/data.yaml", "w") as f:
        f.write(f"path: {DST}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(CLASSES):
            f.write(f"  {i}: {c}\n")
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
