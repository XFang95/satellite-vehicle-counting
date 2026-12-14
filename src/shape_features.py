#!/usr/bin/env python3
"""Shape-based vehicle type recognition (own pipeline, no end-to-end detector).

For every annotated vehicle:
  1. crop ROI, segment foreground (Otsu, polarity from inside-vs-ring contrast)
  2. oriented box via cv2.minAreaRect on the largest foreground component
  3. perspective-warp the oriented box to a canonical 64x32 "top-down" crop
     (length axis horizontal)  -> rotation-normalised
  4. features: physical size, aspect, fill/solidity, Hu moments, HOG,
     left-right and front-back symmetry of the silhouette, contrast stats
Also supports a GSD ladder: images are downsampled by factor f (GSD = 12.5*f cm)
to measure how class separability degrades with coarser imagery.
"""
import glob, os, json
import cv2
import numpy as np
from skimage.feature import hog

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
BASE = str(C.BASE)
DS = str(C.DS)
CLASSES = C.CLASSES
GSD_CM = C.NATIVE_GSD_CM          # VEDAI LCI native GSD
CANON_W, CANON_H = 64, 32

def _order_pts(pts):
    """Order 4 rect points as tl, tr, br, bl."""
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(1); d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)

def _hu(mask):
    m = cv2.resize(mask.astype(np.float32), (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
    hu = cv2.HuMoments(cv2.moments(m)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return np.nan_to_num(hu, nan=0.0, posinf=0.0, neginf=0.0)

def analyze_object(img, box, gsd_cm=GSD_CM):
    """box = (x1,y1,x2,y2) in pixels of `img`. Returns (features, canonical_crop, info)."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    pad = max(3.0, 0.45 * max(bw, bh))
    rx1, ry1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    rx2, ry2 = int(min(W, x2 + pad)), int(min(H, y2 + pad))
    roi = img[ry1:ry2, rx1:rx2]
    if roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    gray_f = gray.astype(np.float32)
    rh, rw = gray.shape
    # inside box vs surrounding ring
    ix1, iy1, ix2, iy2 = int(x1 - rx1), int(y1 - ry1), int(x2 - rx1), int(y2 - ry1)
    inside = np.zeros((rh, rw), bool); inside[max(0, iy1):iy2, max(0, ix1):ix2] = True
    if inside.sum() < 4 or (~inside).sum() < 4:
        return None
    diff = gray_f[inside].mean() - gray_f[~inside].mean()
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thr_type = cv2.THRESH_BINARY if diff > 0 else cv2.THRESH_BINARY_INV
    _, m = cv2.threshold(blur, 0, 255, cv2.THRESH_OTSU + thr_type)
    # keep components whose centroid lies inside the annotated box
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    best, best_area = None, 0
    for i in range(1, n):
        cx, cy = cents[i]
        if 0 <= cy < rh and 0 <= cx < rw and inside[int(min(rh - 1, max(0, cy))), int(min(rw - 1, max(0, cx)))]:
            if stats[i, cv2.CC_STAT_AREA] > best_area:
                best, best_area = i, stats[i, cv2.CC_STAT_AREA]
    if best is None:
        return None
    comp = (lab == best).astype(np.uint8) * 255
    # fill holes
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    comp = np.zeros_like(comp); cv2.drawContours(comp, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    box_area = (ix2 - ix1) * (iy2 - iy1)
    fill_ratio = best_area / max(1.0, box_area)
    seg_ok = 0.12 <= fill_ratio <= 1.6

    if seg_ok:
        ys, xs = np.where(comp > 0)
        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    else:
        rect = ((x2 + x1) / 2 - rx1, (y2 + y1) / 2 - ry1), (bw, bh), 0.0

    (cx, cy), (rw_, rh_), ang = rect
    if rw_ < 1.5 or rh_ < 1.5:
        return None
    pts = _order_pts(cv2.boxPoints(rect))
    # canonical warp: oriented box -> CANON_W x CANON_H (length horizontal)
    edge_top = pts[1] - pts[0]; edge_left = pts[3] - pts[0]
    if np.linalg.norm(edge_top) < np.linalg.norm(edge_left):
        pts = np.array([pts[3], pts[0], pts[1], pts[2]], dtype=np.float32)
        L, S = np.linalg.norm(edge_left), np.linalg.norm(edge_top)
    else:
        L, S = np.linalg.norm(edge_top), np.linalg.norm(edge_left)
    # small margin around the rect
    c = pts.mean(0); pts = c + (pts - c) * 1.06
    dst = np.array([[0, 0], [CANON_W - 1, 0], [CANON_W - 1, CANON_H - 1], [0, CANON_H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(pts.astype(np.float32), dst)
    canon = cv2.warpPerspective(blur, M, (CANON_W, CANON_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    canon_mask = cv2.warpPerspective(comp, M, (CANON_W, CANON_H), flags=cv2.INTER_NEAREST)

    # silhouette shape features (canonical space, scale-free)
    sil = (canon_mask > 127).astype(np.float32)
    sil_f = cv2.resize(sil, (CANON_W, CANON_H))
    lr = 1.0 - np.abs(sil_f - sil_f[:, ::-1]).mean() / max(1e-6, sil_f.mean())
    fb_a = 1.0 - np.abs(sil_f - sil_f[::-1, :]).mean() / max(1e-6, sil_f.mean())
    fb_b = 1.0 - np.abs(sil_f - sil_f[::-1, :][:, ::-1]).mean() / max(1e-6, sil_f.mean())
    fb = max(fb_a, fb_b)
    # 1D width profile along the length axis (4 bins, normalised) = crude silhouette shape
    prof = sil_f.mean(0).reshape(4, CANON_W // 4).mean(1)
    prof = prof / max(1e-6, prof.max())
    cnts2, _ = cv2.findContours((sil_f * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = cv2.contourArea(cv2.convexHull(max(cnts2, key=cv2.contourArea))) if cnts2 else 1.0
    solidity = sil_f.sum() / max(1.0, hull_area)
    # aspect in canonical space, computed on the warp itself (scale free)
    hu = _hu(sil_f)

    # HOG on the canonical crop
    hog_f = hog(cv2.resize(canon, (CANON_W, CANON_H)), orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)

    lum = canon.astype(np.float32)
    ring = lum[:, :2].mean() + lum[:, -2:].mean() + lum[:2].mean() + lum[-2:].mean()
    ring /= 4.0
    contrast = float(lum.std())
    coarse_L = L * gsd_cm / 100.0   # metres (rect length incl. 6% margin)
    coarse_S = S * gsd_cm / 100.0
    geo = np.array([coarse_L, coarse_S, L / max(S, 1e-3), float(best_area) / (L * S), solidity,
                    fill_ratio if seg_ok else -1.0, lr, fb, contrast, 1.0 if seg_ok else 0.0,
                    *(prof.tolist())], dtype=np.float32)
    feat = np.concatenate([geo, hu, hog_f]).astype(np.float32)
    info = dict(L_m=float(coarse_L), W_m=float(coarse_S), aspect=float(L / max(S, 1e-3)), seg_ok=bool(seg_ok))
    return feat, canon.astype(np.uint8), info

def load_split(split, down=1):
    """Yield (img_id, img, [(cls_idx, x1,y1,x2,y2), ...]). Downsample by `down`."""
    imgs = sorted(glob.glob(f"{DS}/images/{split}/*.jpg"))
    for p in imgs:
        img_id = os.path.splitext(os.path.basename(p))[0]
        img = cv2.imread(p)
        if img is None:
            continue
        if down > 1:
            img = cv2.resize(img, (img.shape[1] // down, img.shape[0] // down), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        lbl = f"{DS}/labels/{split}/{img_id}.txt"
        objs = []
        for line in open(lbl):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            objs.append((int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        yield img_id, img, objs

def build(split="train", down=1):
    X, y, crops, meta = [], [], [], []
    n_fail = 0
    for img_id, img, objs in load_split(split, down):
        for c, *box in objs:
            r = analyze_object(img, box, GSD_CM * down)
            if r is None:
                n_fail += 1
                continue
            f, crop, info = r
            X.append(f); y.append(c); crops.append(crop)
            meta.append((img_id, info))
    return dict(X=np.stack(X), y=np.array(y), crops=np.stack(crops), meta=meta, n_fail=n_fail)

if __name__ == "__main__":
    os.makedirs(f"{BASE}/cache", exist_ok=True)
    for split in ("train", "val"):
        d = build(split, 1)
        np.savez_compressed(f"{BASE}/cache/feat_{split}_d1.npz", X=d["X"], y=d["y"], crops=d["crops"])
        print(split, d["X"].shape, "failed", d["n_fail"],
              "seg_ok %.3f" % np.mean([m[1]["seg_ok"] for m in d["meta"]]))
