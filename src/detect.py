#!/usr/bin/env python3
"""Tiled vehicle detection: split a large image into overlapping tiles (TRAQ-style
1024 px / 200 px gap), run YOLO on each tile, shift boxes back and merge with NMS."""
import numpy as np
import torch


def split_tiles(img, tile=1024, overlap=200):
    H, W = img.shape[:2]
    if H <= tile and W <= tile:
        yield 0, 0, W, H
        return
    stride = tile - overlap
    ys = list(range(0, max(1, H - tile + 1), stride))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if ys[-1] + tile < H: ys.append(max(0, H - tile))
    if xs[-1] + tile < W: xs.append(max(0, W - tile))
    for y in ys:
        for x in xs:
            yield x, y, min(W, x + tile), min(H, y + tile)


def nms(boxes, scores, cls, iou_thr=0.5):
    """class-aware NMS via torchvision."""
    if len(boxes) == 0:
        return np.zeros(0, int)
    from torchvision.ops import batched_nms
    keep = batched_nms(torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores, dtype=torch.float32),
                       torch.tensor(cls, dtype=torch.int64), iou_thr)
    return keep.numpy()


def detect_tiled(model, img, imgsz=640, conf=0.25, iou=0.5, tile=1024, overlap=200, device=None, max_det=300):
    """Returns boxes (N,4 xyxy in full-image pixels), cls (N,), conf (N,)."""
    all_b, all_c, all_s = [], [], []
    tiles = list(split_tiles(img, tile, overlap))
    for (x0, y0, x1, y1) in tiles:
        sub = img[y0:y1, x0:x1]
        r = model.predict(sub, imgsz=imgsz, conf=conf, iou=iou, device=device, max_det=max_det, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        b = r.boxes.xyxy.cpu().numpy().copy()
        b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
        all_b.append(b); all_c.append(r.boxes.cls.cpu().numpy().astype(int)); all_s.append(r.boxes.conf.cpu().numpy())
    if not all_b:
        return np.zeros((0, 4), np.float32), np.zeros(0, int), np.zeros(0, np.float32)
    b = np.concatenate(all_b); c = np.concatenate(all_c); s = np.concatenate(all_s)
    keep = nms(b, s, c, iou_thr=iou)
    return b[keep], c[keep], s[keep]
