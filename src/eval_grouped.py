#!/usr/bin/env python3
"""Re-group the 6 VEDAI classes into emission-relevant categories (aligned with the TEPs
emission calculator vehicle types) using the out-of-fold confusion matrix.

Groups:
  LDV  = car                              (passenger car/truck)
  LCV  = van + pickup                     (commercial vans & pickups / light commercial)
  HGV  = truck + camping car              (heavy commercial trucks / large diesel)
  tractor is dropped (off-road, agricultural)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import config as C

GROUPS = {"LDV": [0], "LCV": [1, 2], "HGV": [3, 4]}

def summarize(cm):
    cm = np.array(cm)
    g = np.zeros((3, 3), dtype=int)
    names = list(GROUPS)
    for i, gi in enumerate(names):
        for j, gj in enumerate(names):
            g[i, j] = cm[np.ix_(GROUPS[gi], GROUPS[gj])].sum()
    tp = np.diag(g); sup = g.sum(1); pred = g.sum(0)
    prec = tp / np.maximum(pred, 1); rec = tp / np.maximum(sup, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    acc = tp.sum() / max(g.sum(), 1)
    return dict(groups=names, confusion=g.tolist(), support=sup.tolist(),
                precision=prec.round(3).tolist(), recall=rec.round(3).tolist(), f1=f1.round(3).tolist(),
                macro_f1=float(np.mean(f1)), acc=float(acc))

if __name__ == "__main__":
    src = C.RESULTS / (sys.argv[1] if len(sys.argv) > 1 else "cnn_cv_d1.json")
    d = json.loads(src.read_text())
    out = {"source": src.name}
    if "summary" in d and "oof_confusion" in d["summary"]:
        out["oof"] = summarize(d["summary"]["oof_confusion"])
    out["folds"] = {k: summarize(v["confusion"]) for k, v in d["folds"].items()}
    if out["folds"]:
        out["mean_macro_f1"] = float(np.mean([v["macro_f1"] for v in out["folds"].values()]))
        out["mean_hgv_recall"] = float(np.mean([v["recall"][2] for v in out["folds"].values()]))
    p = C.RESULTS / src.name.replace(".json", "_groups.json")
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({"source": src.name, "mean_macro_f1": out.get("mean_macro_f1"), "mean_hgv_recall": out.get("mean_hgv_recall"),
                      "oof": out.get("oof", {}).get("macro_f1"), "oof_conf": out.get("oof", {}).get("confusion")}, indent=1))
