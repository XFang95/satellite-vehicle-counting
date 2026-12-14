#!/usr/bin/env python3
"""Count vehicles by type in an aerial/satellite image.

Pipeline: YOLO detector (6 classes) -> each box cropped (128 px, 45% margin) ->
ConvNeXt-Tiny crop classifier with 8-way rotation/flip TTA -> counts per class.

  python count_vehicles.py --source some_tile.jpg            # one image, prints counts (JSON + annotated jpg)
  python count_vehicles.py --source some_dir --out results/counts_dir
  python count_vehicles.py --eval-counts                     # count accuracy over data/vedai_yolo/images/val
"""
import argparse, glob, json, os, sys
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision.models import convnext_tiny

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
SIZE = 128
COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 0, 0), (255, 0, 255)]


def load_classifier(weights, device):
    m = convnext_tiny(weights=None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, len(C.CLASSES))
    m.load_state_dict(torch.load(weights, map_location=device))
    m.to(device).eval()
    return m


def crop_boxes(img, boxes, margin=0.45, size=SIZE):
    H, W = img.shape[:2]
    out = []
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        mx, my = margin * w, margin * h
        cx1, cy1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
        cx2, cy2 = int(min(W, x2 + mx)), int(min(H, y2 + my))
        if cx2 - cx1 < 2 or cy2 - cy1 < 2:
            out.append(np.zeros((size, size, 3), np.float32)); continue
        c = img[cy1:cy2, cx1:cx2]
        interp = cv2.INTER_AREA if c.shape[0] > size else cv2.INTER_LINEAR
        out.append(cv2.resize(c, (size, size), interpolation=interp).astype(np.float32))
    return np.stack(out) if out else np.zeros((0, size, size, 3), np.float32)


@torch.no_grad()
def classify(models, crops, device, tta=8):
    if len(crops) == 0:
        return np.zeros((0, len(C.CLASSES)), np.float32)
    x = torch.from_numpy(np.ascontiguousarray(((crops - MEAN) / STD).transpose(0, 3, 1, 2))).float().to(device)
    views = [x] + [torch.rot90(x, k, (2, 3)) for k in (1, 2, 3)]
    if tta >= 8:
        views = views + [torch.flip(v, (3,)) for v in list(views)]
    probs = 0
    for m in models:
        logits = torch.stack([torch.log_softmax(m(v), 1) for v in views]).mean(0)
        probs = probs + torch.exp(logits)
    return (probs / len(models)).cpu().numpy()


def count_image(img, yolo, models, device, conf=0.25, iou=0.5, imgsz=512, refine=True):
    res = yolo.predict(img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4), np.float32)
    det_cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros(0, int)
    det_conf = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros(0)
    counts_det = {c: 0 for c in C.CLASSES}
    for c in det_cls:
        counts_det[C.CLASSES[c]] += 1
    if refine and len(boxes):
        crops = crop_boxes(img, boxes)
        prob = classify(models, crops, device)
        pred = prob.argmax(1)
    else:
        pred = det_cls
        prob = None
    counts = {c: 0 for c in C.CLASSES}
    for c in pred:
        counts[C.CLASSES[c]] += 1
    return dict(counts=counts, counts_detector_only=counts_det, boxes=boxes, det_cls=det_cls,
                det_conf=det_conf, cls_pred=pred, prob=prob)


def draw(img, r):
    im = img.copy()
    for (x1, y1, x2, y2), c, p, cf in zip(r["boxes"], r["cls_pred"], r["prob"] if r["prob"] is not None else [None] * len(r["boxes"]), r["det_conf"]):
        col = COLORS[int(c) % len(COLORS)]
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 1)
        label = f"{C.CLASSES[int(c)][:4]}"
        if p is not None:
            label += f" {p[int(c)]:.2f}"
        cv2.putText(im, label, (int(x1), max(8, int(y1) - 2)), cv2.FONT_HERSHEY_PLAIN, 0.7, col, 1)
    return im


def gt_counts(img_id):
    p = C.DS / "labels" / "val" / f"{img_id}.txt"
    cnt = {c: 0 for c in C.CLASSES}
    for line in open(p):
        if line.strip():
            cnt[C.CLASSES[int(line.split()[0])]] += 1
    return cnt


def eval_counts(args, yolo, models, device):
    folds = C.get_folds()
    fold_models = {k: [m] for k, m in models.items()} if isinstance(models, dict) else {}
    imgs = sorted(glob.glob(str(C.DS / "images" / "val" / "*.jpg")))
    rows = []
    for ip in imgs:
        img_id = os.path.splitext(os.path.basename(ip))[0]
        img = cv2.imread(ip)
        fk = folds[img_id]
        mdls = fold_models[fk] if fold_models else models          # OOF: model that never saw this image
        r = count_image(img, yolo, mdls, device, conf=args.conf, iou=args.iou, imgsz=args.imgsz, refine=not args.no_refine)
        gt = gt_counts(img_id)
        rows.append(dict(img=img_id, gt=gt, pred=r["counts"], pred_det=r["counts_detector_only"],
                         n_gt=sum(gt.values()), n_pred=sum(r["counts"].values())))
    out = C.RESULTS / "count_eval.json"
    out.write_text(json.dumps(rows, indent=0))
    cls = C.CLASSES
    for key in ("pred", "pred_det"):
        mae_cls = {c: float(np.mean([abs(r[key][c] - r["gt"][c]) for r in rows])) for c in cls}
        tot_err = [abs(sum(r[key].values()) - r["n_gt"]) for r in rows]
        tot_gt = sum(r["n_gt"] for r in rows); tot_pred = sum(sum(r[key].values()) for r in rows)
        # count accuracy: fraction of images whose per-class count vector matches GT exactly? too strict; report MAE + bias
        print(f"[{key}] total GT {tot_gt} vs predicted {tot_pred} ({(tot_pred/tot_gt-1)*100:+.1f}%); "
              f"total-count MAE {np.mean(tot_err):.2f} veh/img; per-class MAE {{" +
              ", ".join(f"{c}: {mae_cls[c]:.2f}" for c in cls) + "}")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="image file or directory")
    ap.add_argument("--out", default=str(C.RESULTS / "counts"))
    ap.add_argument("--yolo", default=str(C.RUNS / "yolo11s_512" / "weights" / "best.pt"))
    ap.add_argument("--cls-dir", default=str(C.MODELS))
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--eval-counts", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from ultralytics import YOLO
    yolo = YOLO(args.yolo)
    cls_files = sorted(glob.glob(os.path.join(args.cls_dir, "convnext_tiny_d1_fold*.pt")))
    models = {int(os.path.basename(f).split("fold")[1].split(".")[0]): load_classifier(f, device) for f in cls_files}
    if args.eval_counts:
        eval_counts(args, yolo, models, device); return
    if not args.source:
        ap.error("--source or --eval-counts required")
    files = [args.source] if os.path.isfile(args.source) else sorted(glob.glob(os.path.join(args.source, "*.jpg")) + glob.glob(os.path.join(args.source, "*.png")))
    os.makedirs(args.out, exist_ok=True)
    all_counts = []
    for f in files:
        img = cv2.imread(f)
        r = count_image(img, yolo, list(models.values()), device, conf=args.conf, iou=args.iou, imgsz=args.imgsz, refine=not args.no_refine)
        name = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(args.out, f"{name}_annotated.jpg"), draw(img, r))
        rec = {"image": name, "counts": r["counts"], "counts_detector_only": r["counts_detector_only"], "total": sum(r["counts"].values())}
        all_counts.append(rec)
        print(json.dumps(rec, ensure_ascii=False))
    with open(os.path.join(args.out, "counts.json"), "w") as fh:
        json.dump(all_counts, fh, indent=1)
    print("saved", os.path.join(args.out, "counts.json"))


if __name__ == "__main__":
    main()
