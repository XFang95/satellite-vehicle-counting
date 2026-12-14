#!/usr/bin/env python3
"""Fine-tuned CNN crop classifier with image-level k-fold CV, rotation augmentation and
8-way rotation/flip TTA.  Usage:
  python train_crops_cnn.py --down 1 --folds 0,1,2,3,4 --epochs 12 --arch convnext_tiny --size 128
Writes results/cnn_cv_d{down}.json (+ confusion matrix png, OOF predictions).
"""
import argparse, json, os, sys, time
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights, resnet50, ResNet50_Weights
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from crops import all_objects

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


class CropDS(Dataset):
    def __init__(self, crops, y, size, augment=False):
        self.crops, self.y, self.size, self.aug = crops, y, size, augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        im = self.crops[i].astype(np.float32)
        s = im.shape[0]
        if self.aug:
            ang = np.random.uniform(0, 360)
            M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, np.random.uniform(0.88, 1.12))
            im = cv2.warpAffine(im, M, (s, s), borderMode=cv2.BORDER_REFLECT)
            if np.random.rand() < 0.5:
                im = im[:, ::-1]
            im = im * np.random.uniform(0.85, 1.15) + np.random.uniform(-15, 15)
            if self.size != s:
                im = cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        elif self.size != s:
            im = cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_AREA)
        im = (im - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float(), int(self.y[i])


def make_model(arch, n_cls):
    if arch == "convnext_tiny":
        m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_cls)
    elif arch == "resnet50":
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_cls)
    else:
        raise ValueError(arch)
    return m


@torch.no_grad()
def predict(model, X, size, bs=256, tta=8, device="cuda"):
    model.eval()
    probs = []
    for i in range(0, len(X), bs):
        im = X[i:i + bs].astype(np.float32)
        if size != im.shape[1]:
            im = np.stack([cv2.resize(c, (size, size)) for c in im])
        im = (im - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(im.transpose(0, 3, 1, 2))).float().to(device)
        views = [x]
        if tta >= 4:
            views += [torch.rot90(x, k, (2, 3)) for k in (1, 2, 3)]
        if tta >= 8:
            views += [torch.flip(v, (3,)) for v in list(views)]
        logits = torch.stack([torch.log_softmax(model(v), 1) for v in views]).mean(0)
        probs.append(torch.exp(logits).cpu().numpy())
    return np.concatenate(probs)


def run_fold(obj, folds, args, device):
    X, y = obj["crops"], obj["y"]
    tr = ~np.isin(obj["fold"], folds)
    va = np.isin(obj["fold"], folds)
    counts = np.bincount(y[tr], minlength=len(C.CLASSES)).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device), label_smoothing=0.05)
    model = make_model(args.arch, len(C.CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    dl = DataLoader(CropDS(X[tr], y[tr], args.size, augment=True), batch_size=args.bs, shuffle=True,
                    num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.25)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = n = 0
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(yb); n += len(yb)
        print(f"  epoch {ep+1}/{args.epochs} loss={tot/n:.3f} ({time.time()-t0:.0f}s)", flush=True)
    prob = predict(model, X[va], args.size, tta=args.tta, device=device)
    return prob, y[va], model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--down", type=int, default=1); ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--arch", default="convnext_tiny")
    ap.add_argument("--size", type=int, default=128); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    obj = all_objects(args.down, 128)
    folds = [int(f) for f in args.folds.split(",")]
    print(f"objects={len(obj['y'])} down={args.down} folds={folds} device={device}", flush=True)

    out_path = C.RESULTS / f"cnn_cv_d{args.down}{args.tag}.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {"down": args.down, "arch": args.arch, "size": args.size, "folds": {}}
    oof_probs = []
    for fd in folds:
        t0 = time.time()
        prob, yv, model = run_fold(obj, [fd], args, device)
        pred = prob.argmax(1)
        cr = classification_report(yv, pred, labels=list(range(len(C.CLASSES))), target_names=C.CLASSES, zero_division=0, output_dict=True)
        res["folds"][str(fd)] = dict(
            acc=float(accuracy_score(yv, pred)), macro_f1=float(f1_score(yv, pred, average="macro", zero_division=0)),
            per_class={c: {k: float(v) for k, v in cr[c].items()} for c in C.CLASSES},
            confusion=confusion_matrix(yv, pred, labels=list(range(len(C.CLASSES)))).tolist(),
            support={c: int(cr[c]["support"]) for c in C.CLASSES})
        oof_probs.append(dict(fold=fd, prob=prob.astype(np.float32), y=yv))
        torch.save(model.state_dict(), C.MODELS / f"{args.arch}_d{args.down}_fold{fd}.pt")
        json.dump(res, open(out_path, "w"), indent=1)
        print(f"fold {fd}: acc={res['folds'][str(fd)]['acc']:.3f} macroF1={res['folds'][str(fd)]['macro_f1']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    # aggregate across all folds done so far (mean±std over folds + pooled OOF confusion)
    fl = list(res["folds"].values())
    res["summary"] = {
        "n_folds": len(fl),
        "acc_mean": float(np.mean([f["acc"] for f in fl])), "acc_std": float(np.std([f["acc"] for f in fl])),
        "macro_f1_mean": float(np.mean([f["macro_f1"] for f in fl])), "macro_f1_std": float(np.std([f["macro_f1"] for f in fl])),
        "per_class_recall_mean": {c: float(np.mean([f["per_class"][c]["recall"] for f in fl])) for c in C.CLASSES},
        "per_class_recall_std": {c: float(np.std([f["per_class"][c]["recall"] for f in fl])) for c in C.CLASSES},
        "per_class_f1_mean": {c: float(np.mean([f["per_class"][c]["f1-score"] for f in fl])) for c in C.CLASSES},
        "per_class_support_total": {c: int(sum(f["support"][c] for f in fl)) for c in C.CLASSES},
    }
    json.dump(res, open(out_path, "w"), indent=1)
    # pooled OOF
    yy = np.concatenate([o["y"] for o in oof_probs]); pp = np.concatenate([o["prob"].argmax(1) for o in oof_probs])
    cm = confusion_matrix(yy, pp, labels=list(range(len(C.CLASSES))))
    res["summary"]["oof_confusion"] = cm.tolist()
    res["summary"]["oof_acc"] = float(accuracy_score(yy, pp))
    res["summary"]["oof_macro_f1"] = float(f1_score(yy, pp, average="macro", zero_division=0))
    json.dump(res, open(out_path, "w"), indent=1)
    print("SUMMARY", json.dumps({k: v for k, v in res["summary"].items() if k in ("n_folds", "acc_mean", "macro_f1_mean", "oof_acc", "oof_macro_f1")}))
    print("per-class F1:", {k: round(v, 2) for k, v in res["summary"]["per_class_f1_mean"].items()})
    print("OOF confusion:\n", cm)


if __name__ == "__main__":
    main()
