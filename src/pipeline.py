#!/usr/bin/env python3
"""End-to-end: satellite/aerial image -> per-type vehicle counts.

    # local image (any size; tiled automatically if larger than --tile)
    python src/pipeline.py --source tile.jpg --out results/demo

    # fetch a Google Static Maps image first (needs GOOGLE_MAPS_API_KEY)
    python src/pipeline.py --lat 43.6594 --lon -79.3545 --zoom 19 --scale 2 --out results/toronto

    # a directory of images, one CSV row per image
    python src/pipeline.py --source data/images --csv results/counts.csv

Pipeline: YOLO detector (tiled) -> optional ConvNeXt-Tiny crop classifier (TTA) ->
counts per class -> annotated image + JSON (+ CSV, optional emission estimate).
"""
import argparse, csv, glob, json, os, sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import count_vehicles as cvh
from detect import detect_tiled
from emission import estimate
import download_tiles


def run_one(img_path, yolo, models, device, args, out_dir, tag):
    img = cv2.imread(img_path)
    if img is None:
        raise SystemExit(f"cannot read {img_path}")
    boxes, det_cls, conf = detect_tiled(yolo, img, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                        tile=args.tile, overlap=args.overlap, device=device)
    counts_det = {c: 0 for c in C.CLASSES}
    for c in det_cls:
        counts_det[C.CLASSES[int(c)]] += 1
    if boxes.shape[0] and not args.no_refine and models:
        prob = cvh.classify(models, cvh.crop_boxes(img, boxes), device)
        cls = prob.argmax(1)
    else:
        prob, cls = None, det_cls
    counts = {c: 0 for c in C.CLASSES}
    for c in cls:
        counts[C.CLASSES[int(c)]] += 1
    # annotated image
    vis = img.copy()
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        col = cvh.COLORS[int(cls[i]) % len(cvh.COLORS)]
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        label = C.CLASSES[int(cls[i])] + (f" {prob[i, cls[i]]:.2f}" if prob is not None else "")
        cv2.putText(vis, label, (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_PLAIN, 0.9, col, 1)
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, f"{tag}_annotated.jpg"), vis)
    with open(os.path.join(out_dir, f"{tag}_detections.csv"), "w", newline="") as fh:
        dw = csv.writer(fh); dw.writerow(["idx", "x1", "y1", "x2", "y2", "class", "class_detector", "conf", "prob"])
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            dw.writerow([i, round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1),
                         C.CLASSES[int(cls[i])], C.CLASSES[int(det_cls[i])], round(float(conf[i]), 3),
                         round(float(prob[i, cls[i]]), 3) if prob is not None else ""])
    rec = {"image": tag, "source": os.path.basename(img_path), "counts": counts,
           "counts_detector_only": counts_det, "total": int(sum(counts.values())),
           "width": int(img.shape[1]), "height": int(img.shape[0]), "conf_threshold": args.conf}
    if args.emission:
        rec["emission"] = estimate(counts)
    with open(os.path.join(out_dir, f"{tag}_counts.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="image file or directory")
    ap.add_argument("--lat", type=float); ap.add_argument("--lon", type=float)
    ap.add_argument("--zoom", type=int, default=19); ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--yolo", default=os.environ.get("VEHICLE_YOLO_WEIGHTS", "models/yolo11m_best.pt"))
    ap.add_argument("--cls-dir", default="models")
    ap.add_argument("--conf", type=float, default=0.35); ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tile", type=int, default=1024); ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--no-refine", action="store_true", help="use YOLO class labels directly")
    ap.add_argument("--emission", action="store_true", help="add illustrative Tier-1 NOx/PM estimate")
    ap.add_argument("--csv", help="append one row per image to this CSV")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from ultralytics import YOLO
    if not os.path.exists(args.yolo):
        raise SystemExit(f"YOLO weights not found: {args.yolo} (set --yolo or VEHICLE_YOLO_WEIGHTS)")
    yolo = YOLO(args.yolo)
    cls_files = sorted(glob.glob(os.path.join(args.cls_dir, "convnext_tiny_d1_fold*.pt")))
    models = [cvh.load_classifier(f, device) for f in cls_files]
    print(f"device={device} yolo={args.yolo} classifier_models={len(models)}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    if args.lat is not None and args.lon is not None:
        p = os.path.join(args.out, "download.png")
        info = download_tiles.download_image(args.lat, args.lon, p, args.width, args.height, args.zoom, args.scale)
        print("downloaded:", json.dumps(info))
        with open(os.path.join(args.out, "geo.json"), "w") as fh:
            json.dump(info, fh, indent=1)
        files = [p]
    elif args.source:
        files = [args.source] if os.path.isfile(args.source) else sorted(
            glob.glob(os.path.join(args.source, "*.jpg")) + glob.glob(os.path.join(args.source, "*.png")) +
            glob.glob(os.path.join(args.source, "*.tif")))
    else:
        ap.error("need --source or --lat/--lon")

    rows = []
    for f in files:
        tag = os.path.splitext(os.path.basename(f))[0]
        rec = run_one(f, yolo, models, device, args, args.out, tag)
        rows.append(rec)
        print(json.dumps({"image": tag, "counts": rec["counts"], "total": rec["total"]}), flush=True)
    if args.csv:
        cols = ["image"] + C.CLASSES + ["total"]
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols); 
            if new: w.writeheader()
            for r in rows:
                w.writerow({"image": r["image"], **r["counts"], "total": r["total"]})
        print("appended", len(rows), "rows to", args.csv)


if __name__ == "__main__":
    main()
