#!/usr/bin/env python3
"""Confidence-threshold sweep for the counting pipeline (detector only vs detector+classifier).

Detects once per val image at a very low conf, then post-filters boxes by threshold, so the
whole sweep costs one forward pass. Prints count bias / MAE / exact-match per threshold.
Usage: python conf_sweep.py [--yolo path] [--imgsz 640] [--tag yolo11m_640]
"""
import argparse, glob, json, os, sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import count_vehicles as cv2c

THRS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default=str(C.RUNS / "yolo11s_512" / "weights" / "best.pt"))
    ap.add_argument("--cls-dir", default=str(C.MODELS))
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--tag", default="yolo11s_512")
    ap.add_argument("--lowconf", type=float, default=0.03)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from ultralytics import YOLO
    yolo = YOLO(a.yolo)
    cls_files = sorted(glob.glob(os.path.join(a.cls_dir, "convnext_tiny_d1_fold*.pt")))
    models = {int(os.path.basename(f).split("fold")[1].split(".")[0]): cv2c.load_classifier(f, device) for f in cls_files}
    folds = C.get_folds()
    imgs = sorted(glob.glob(str(C.DS / "images" / "val" / "*.jpg")))

    recs = []
    for ip in imgs:
        img_id = os.path.splitext(os.path.basename(ip))[0]
        img = cv2.imread(ip)
        gt = cv2c.gt_counts(img_id)
        res = yolo.predict(img, imgsz=a.imgsz, conf=a.lowconf, iou=0.5, device=device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy(); detcls = res.boxes.cls.cpu().numpy().astype(int); conf = res.boxes.conf.cpu().numpy()
        m = models[folds[img_id]]
        if len(boxes):
            prob = cv2c.classify([m], cv2c.crop_boxes(img, boxes), device)
            refcls = prob.argmax(1)
        else:
            prob = np.zeros((0, len(C.CLASSES)), np.float32); refcls = np.zeros(0, int)
        recs.append(dict(gt=gt, detcls=detcls, refcls=refcls, conf=conf))

    out = {"tag": a.tag, "yolo": a.yolo, "imgsz": a.imgsz, "n_images": len(recs), "thresholds": {}}
    for t in THRS:
        for mode in ("det", "ref"):
            bias_num = bias_den = 0; mae = []; exact = []; within1 = []
            for r in recs:
                sel = r["conf"] >= t
                cls = r["detcls"][sel] if mode == "det" else r["refcls"][sel]
                cnt = np.bincount(cls, minlength=len(C.CLASSES)) if len(cls) else np.zeros(len(C.CLASSES), int)
                gt = np.array([r["gt"][c] for c in C.CLASSES])
                bias_num += cnt.sum(); bias_den += gt.sum()
                mae.append(abs(cnt.sum() - gt.sum())); exact.append(int((cnt == gt).all())); within1.append(int(abs(cnt.sum() - gt.sum()) <= 1))
            key = f"{t:.2f}"
            out["thresholds"].setdefault(key, {})[mode] = dict(
                bias=float(bias_num / bias_den - 1), total_mae=float(np.mean(mae)),
                exact_rate=float(np.mean(exact)), within1_rate=float(np.mean(within1)), n_pred=int(bias_num))
    p = C.RESULTS / f"conf_sweep_{a.tag}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"{a.tag}  images={len(recs)}")
    print("| conf | mode | total bias | total MAE | exact img | within±1 |")
    print("|---|---|---|---|---|---|")
    for t in THRS:
        for mode in ("det", "ref"):
            m = out["thresholds"][f"{t:.2f}"][mode]
            print(f"| {t:.2f} | {mode} | {100*m['bias']:+.1f}% | {m['total_mae']:.2f} | {100*m['exact_rate']:.0f}% | {100*m['within1_rate']:.0f}% |")


if __name__ == "__main__":
    main()
