#!/usr/bin/env python3
"""Train/evaluate the handcrafted shape classifier (HistGradientBoosting, LinearSVC).

Usage: python src/train_shape_clf.py [down_factor ...]
Results are appended to results/shape_clf_metrics.json
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
BASE = str(C.BASE)
import shape_features as sf

CLASSES = sf.CLASSES
GEO = 14; HU = 7; HOG_DIM = 777 - GEO - HU
SYM_IDX = [6, 7]
HOG_IDX = list(range(GEO + HU, GEO + HU + HOG_DIM))

def load_feats(down, split):
    npz = f"{BASE}/cache/feat_{split}_d{down}.npz"
    if not os.path.exists(npz):
        d = sf.build(split, down)
        os.makedirs(f"{BASE}/cache", exist_ok=True)
        np.savez_compressed(npz, X=d["X"], y=d["y"], crops=d["crops"])
        print(f"built {npz} shape={d['X'].shape} failed={d['n_fail']}")
    z = np.load(npz)
    return z["X"], z["y"]

def report(name, y_true, y_pred):
    labels = list(range(len(CLASSES)))
    cr = classification_report(y_true, y_pred, labels=labels, target_names=CLASSES, zero_division=0, output_dict=True)
    return dict(model=name, acc=float(accuracy_score(y_true, y_pred)),
                macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                weighted_f1=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
                per_class={c: {k: float(v) for k, v in cr[c].items()} for c in CLASSES},
                confusion=confusion_matrix(y_true, y_pred, labels=labels).tolist())

def plot_cm(cm, title, path):
    cm = np.array(cm); fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=8); ax.set_yticklabels(CLASSES, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)

def main():
    downs = [int(a) for a in sys.argv[1:]] or [1]
    os.makedirs(f"{BASE}/results", exist_ok=True)
    out_path = f"{BASE}/results/shape_clf_metrics.json"
    all_res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for down in downs:
        Xtr, ytr = load_feats(down, "train"); Xva, yva = load_feats(down, "val")
        Xtr = np.nan_to_num(Xtr, nan=0, posinf=0, neginf=0); Xva = np.nan_to_num(Xva, nan=0, posinf=0, neginf=0)
        print(f"\n=== down={down}  GSD={12.5*down:.0f}cm  train {Xtr.shape} val {Xva.shape}")
        models = {
            "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, class_weight="balanced", random_state=0),
            "svm": make_pipeline(StandardScaler(), LinearSVC(C=1.0, class_weight="balanced", max_iter=4000)),
            "rf": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=4, random_state=0),
        }
        res = {"down": down, "gsd_cm": 12.5 * down, "models": {}, "ablations": {}}
        best_name, best_f1, best_pred = None, -1, None
        for name, m in models.items():
            m.fit(Xtr, ytr); pred = m.predict(Xva)
            r = report(name, yva, pred); res["models"][name] = r
            print(f"{name:4s} acc={r['acc']:.3f} macroF1={r['macro_f1']:.3f}")
            if r["macro_f1"] > best_f1: best_name, best_f1, best_pred = name, r["macro_f1"], pred
        res["best"] = best_name
        # ablations on the best model family (hgb): drop symmetry feats / drop HOG
        for ab, keep in {"no_sym": [i for i in range(Xtr.shape[1]) if i not in SYM_IDX],
                         "no_hog": [i for i in range(Xtr.shape[1]) if i not in HOG_IDX],
                         "geo_only": list(range(0, GEO))}.items():
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, class_weight="balanced", random_state=0)
            m.fit(Xtr[:, keep], ytr); pred = m.predict(Xva[:, keep])
            r = report(ab, yva, pred); res["ablations"][ab] = {"acc": r["acc"], "macro_f1": r["macro_f1"]}
            print(f"  ablation {ab:8s} acc={r['acc']:.3f} macroF1={r['macro_f1']:.3f}")
        key = f"d{down}"
        all_res[key] = res
        json.dump(all_res, open(out_path, "w"), indent=1)
        if down == 1:
            plot_cm(res["models"][best_name]["confusion"], f"shape+{best_name}  GSD 12.5cm", f"{BASE}/results/cm_shape_d1.png")
            # save best preds for error analysis
            np.save(f"{BASE}/results/pred_shape_d1.npy", best_pred)
        print(f"best={best_name} per-class recall:",
              {c: round(res["models"][best_name]["per_class"][c]["recall"], 2) for c in CLASSES})

if __name__ == "__main__":
    main()
