#!/usr/bin/env python3
"""Aggregate results/*.json + YOLO runs into results/REPORT.md (tables only, numbers first)."""
import csv, json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

CL = C.CLASSES
L = []
def w(s=""): L.append(s)

w("# Vehicle type recognition from satellite imagery — results")
w()

# ---------- 1. crop classifier CV at native GSD
cv1 = C.RESULTS / "cnn_cv_d1.json"
if cv1.exists():
    d = json.loads(cv1.read_text()); s = d["summary"]
    w("## 1. Crop classifier (ConvNeXt-Tiny, 128px, 5-fold image-level CV, 12.5 cm/px)")
    w()
    w(f"- folds: {s['n_folds']}; accuracy {s['acc_mean']:.3f} ± {s['acc_std']:.3f}; **macro F1 {s['macro_f1_mean']:.3f} ± {s['macro_f1_std']:.3f}**")
    w(f"- pooled OOF: acc {s['oof_acc']:.3f}, macro F1 {s['oof_macro_f1']:.3f}")
    w()
    w("| class | n (OOF) | F1 (mean±std over folds) | recall (mean) | precision (mean) |")
    w("|---|---|---|---|---|")
    for c in CL:
        f1s = [f["per_class"][c]["f1-score"] for f in d["folds"].values()]
        rs = [f["per_class"][c]["recall"] for f in d["folds"].values()]
        ps = [f["per_class"][c]["precision"] for f in d["folds"].values()]
        w(f"| {c} | {s['per_class_support_total'][c]} | {np.mean(f1s):.2f} ± {np.std(f1s):.2f} | {np.mean(rs):.2f} | {np.mean(ps):.2f} |")
    w()
    cm = s.get("oof_confusion")
    if cm:
        w("OOF confusion matrix (rows=true, cols=pred), order: " + ", ".join(CL))
        w("```")
        for r in cm: w(" ".join(f"{v:5d}" for v in r))
        w("```")
        w()

# ---------- 2. emission-grouped
g = C.RESULTS / "cnn_cv_d1_groups.json"
if g.exists():
    d = json.loads(g.read_text())
    w("## 2. Emission-relevant grouping (LDV=car, LCV=van+pickup, HGV=truck+camping car; tractor dropped)")
    w()
    w(f"- fold-mean macro F1 {d['mean_macro_f1']:.3f}; OOF macro F1 {d['oof']['macro_f1']:.3f}; HGV recall (mean) {d['mean_hgv_recall']:.3f}")
    w(f"- OOF confusion: {d['oof']['confusion']}  (support {d['oof']['support']})")
    w()

# ---------- 3. GSD ladder
rows = []
for down in (1, 2, 4, 8):
    p = C.RESULTS / f"cnn_cv_d{down}.json"
    if p.exists():
        d = json.loads(p.read_text()); s = d["summary"]
        folds = list(d["folds"].keys())
        # restrict to folds present in all levels for a fair curve
        rows.append((down, s["acc_mean"], s["macro_f1_mean"], s["macro_f1_std"], s["per_class_recall_mean"],
                     {c: s["per_class_f1_mean"][c] for c in CL}, len(folds), ",".join(folds)))
if rows:
    common = set(rows[0][7].split(","))
    for r in rows[1:]: common &= set(r[7].split(","))
    w("## 3. GSD ladder (same classifier, images downsampled to 25/50/100 cm/px)")
    w()
    w("| GSD | folds | acc | macro F1 | " + " | ".join(c + " F1" for c in CL) + " |")
    w("|---|---|---|---|" + "---|" * len(CL))
    for down, acc, mf1, mf1s, rec, f1, nf, fl in rows:
        # recompute over the common folds for apples-to-apples
        d = json.loads((C.RESULTS / f"cnn_cv_d{down}.json").read_text())
        ff = [d["folds"][k]["per_class"][c]["f1-score"] for k in common for c in CL]
        f1c = {c: np.mean([d["folds"][k]["per_class"][c]["f1-score"] for k in common]) for c in CL}
        mf = np.mean([d["folds"][k]["macro_f1"] for k in common]); ac = np.mean([d["folds"][k]["acc"] for k in common])
        w(f"| {12.5*down:.0f} cm | {len(common)} | {ac:.3f} | {mf:.3f} | " + " | ".join(f"{f1c[c]:.2f}" for c in CL) + " |")
    w()
    w(f"common folds: {sorted(common)}")
    w()

# ---------- 4. handcrafted baseline
for name, path, title in [("shape+GBDT (handcrafted features)", "shape_clf_metrics.json", "Handcrafted shape/geometry + HOG features, HistGradientBoosting (val split, single run)"),
                          ("frozen MobileNetV3 + logreg", "cnn_metrics.json", "Frozen ImageNet features (MobileNetV3-Small) + logistic regression")]:
    p = C.RESULTS / path
    if p.exists():
        d = json.loads(p.read_text())
        w(f"## 4. Baseline: {title}")
        w()
        if "d1" in d:
            b = d["d1"]["models"][d["d1"]["best"]]
            w(f"- acc {b['acc']:.3f}, macro F1 {b['macro_f1']:.3f}; per-class F1: " +
              ", ".join(f"{c} {b['per_class'][c]['f1-score']:.2f}" for c in CL))
        elif "frozen_d1" in d:
            b = d["frozen_d1"]["logreg"]
            w(f"- acc {b['acc']:.3f}, macro F1 {b['macro_f1']:.3f}; per-class F1: " +
              ", ".join(f"{c} {b['per_class'][c]['f1-score']:.2f}" for c in CL))
        w()

# ---------- 5. YOLO
for rc in sorted(C.RUNS.rglob("results.csv")):
    rows_csv = list(csv.DictReader(open(rc)))
    if not rows_csv: continue
    rows_csv = [{k.strip(): v for k, v in r.items()} for r in rows_csv]
    key = "metrics/mAP50(B)"
    best = max(rows_csv, key=lambda r: float(r.get(key) or 0))
    w(f"## 5. YOLO detector — {rc.parent.name}")
    w()
    w(f"- epochs: {len(rows_csv)}; best epoch {best['epoch']}: P {float(best['metrics/precision(B)']):.3f}, R {float(best['metrics/recall(B)']):.3f}, "
      f"mAP50 {float(best['metrics/mAP50(B)']):.3f}, mAP50-95 {float(best['metrics/mAP50-95(B)']):.3f}")
    w()


# ---------- 6. emission-weighted view (TEPs vehicle types)
ew = C.RESULTS / "emission_weight.json"
if ew.exists():
    e = json.loads(ew.read_text())
    w("## 6. Emission-relevant view (urban fleet, HGV = truck only; EF Tier-1 grounded NOx g/km: LDV 0.40, LCV 1.0, HGV 6.5)")
    w()
    w(f"folds pooled: {e['common_folds']}; TEPs emission-mass shares (LDV, LCV, HGV): {e['teps_emission_shares']}")
    w()
    w("| GSD | truck recall | NOx capture (VEDAI counts) | NOx bias (VEDAI counts) | reported/actual trucks | NOx bias (TEPs shares) | capture (TEPs shares) |")
    w("|---|---|---|---|---|---|---|")
    for k in sorted(e["levels"], key=int):
        l = e["levels"][k]; m = l["urban_nox_tier1"]; t = l["teps_share_nox_tier1"]
        w(f"| {12.5*int(k):.0f} cm | {m['hgv_recall']:.2f} | {m['capture']:.2f} | {100*m['total_error']:+.1f}% | {m['hgv_count_ratio']:.2f} | "
          f"{100*t['total_error']:+.1f}% | {t['capture']:.2f} |")
    w()

(C.RESULTS / "REPORT.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
