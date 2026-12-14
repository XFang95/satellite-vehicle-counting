"""Minimal VOC-style AP@0.5 evaluator for AABB detections (same protocol for both models)."""
import json, sys, numpy as np


def iou(a, b):
    xx1 = max(a[0], b[0]); yy1 = max(a[1], b[1]); xx2 = min(a[2], b[2]); yy2 = min(a[3], b[3])
    w = max(0.0, xx2 - xx1); h = max(0.0, yy2 - yy1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def ap50(gt, dets, cls, thr=0.5):
    """gt: {img: [(cls, x1,y1,x2,y2)]}; dets: {img: [(cls, x1,y1,x2,y2,score)]}"""
    all_d = []
    for img, ds in dets.items():
        for d in ds:
            if d[0] == cls:
                all_d.append((d[5], img, d[1:5], cls))
    all_d.sort(key=lambda x: -x[0])
    gt_cls = {img: [g[1:5] for g in gs if g[0] == cls] for img, gs in gt.items()}
    npos = sum(len(v) for v in gt_cls.values())
    if npos == 0:
        return None, 0
    matched = {img: [False] * len(boxes) for img, boxes in gt_cls.items()}
    tp = np.zeros(len(all_d)); fp = np.zeros(len(all_d))
    for i, (s, img, box, _) in enumerate(all_d):
        best, bi = 0.0, -1
        for j, g in enumerate(gt_cls.get(img, [])):
            if matched[img][j]:
                continue
            v = iou(box, g)
            if v > best:
                best, bi = v, j
        if best >= thr and bi >= 0:
            matched[img][bi] = True; tp[i] = 1
        else:
            fp[i] = 1
    tpc = np.cumsum(tp); fpc = np.cumsum(fp)
    rec = tpc / npos; prec = tpc / np.maximum(tpc + fpc, 1e-9)
    mrec = np.concatenate(([0.0], rec, [1.0])); mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, npos


def report(gt, dets, classes=("small-vehicle", "large-vehicle")):
    out = {}
    aps = []
    for c, name in enumerate(classes):
        a, n = ap50(gt, dets, c)
        out[name] = {"ap50": a, "n_gt": n}
        if a is not None:
            aps.append(a)
    out["mAP50"] = float(np.mean(aps)) if aps else None
    return out


def load_gt_from_labels(label_dir, class_map, img_ids):
    """yolo labels -> mapped 2-class GT. class_map: {vedai_cls_idx: 0|1}"""
    gt = {}
    for img in img_ids:
        boxes = []
        for line in open(f"{label_dir}/{img}.txt"):
            if not line.strip(): continue
            c, cx, cy, w, h = line.split()
            c = int(c)
            if c not in class_map: continue
            cx, cy, w, h = float(cx) * 256, float(cy) * 256, float(w) * 256, float(h) * 256
            boxes.append((class_map[c], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        gt[img] = boxes
    return gt
