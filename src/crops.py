"""Crop cache: for every annotated vehicle, a square crop around its box (margin-expanded), resized."""
import glob, os
import numpy as np
import cv2
from config import DS, CACHE, get_folds


def load_split(split, down=1):
    imgs = sorted(glob.glob(str(DS / "images" / split / "*.jpg")))
    for p in imgs:
        img_id = os.path.splitext(os.path.basename(p))[0]
        img = cv2.imread(p)
        if img is None:
            continue
        if down > 1:
            img = cv2.resize(img, (img.shape[1] // down, img.shape[0] // down), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        objs = []
        for line in open(DS / "labels" / split / f"{img_id}.txt"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            objs.append((int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        yield img_id, img, objs


def build_crops(down=1, size=128, margin=0.45, force=False):
    out = {}
    for split in ("train", "val"):
        path = CACHE / f"crops{size}_{split}_d{down}.npz"
        if path.exists() and not force:
            z = np.load(path, allow_pickle=False)
            out[split] = (z["crops"], z["y"], z["img_ids"]); continue
        cr, ys, ids = [], [], []
        for img_id, img, objs in load_split(split, down):
            H, W = img.shape[:2]
            for c, x1, y1, x2, y2 in objs:
                w, h = x2 - x1, y2 - y1
                if w < 1.5 or h < 1.5:
                    continue
                mx, my = margin * w, margin * h
                cx1, cy1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
                cx2, cy2 = int(min(W, x2 + mx)), int(min(H, y2 + my))
                if cx2 - cx1 < 3 or cy2 - cy1 < 3:
                    continue
                crop = img[cy1:cy2, cx1:cx2]
                interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
                cr.append(cv2.resize(crop, (size, size), interpolation=interp))
                ys.append(c); ids.append(img_id)
        cr = np.stack(cr); ys = np.array(ys, dtype=np.int64)
        np.savez_compressed(path, crops=cr, y=ys, img_ids=np.array(ids))
        out[split] = (cr, ys, np.array(ids))
    return out


def all_objects(down=1, size=128):
    """pool train+val, attach fold index per object."""
    d = build_crops(down, size)
    folds = get_folds()
    crops = np.concatenate([d["train"][0], d["val"][0]])
    y = np.concatenate([d["train"][1], d["val"][1]])
    ids = np.concatenate([d["train"][2], d["val"][2]])
    fold = np.array([folds[i] for i in ids], dtype=np.int64)
    return dict(crops=crops, y=y, img_ids=ids, fold=fold)
