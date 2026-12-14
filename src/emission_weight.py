#!/usr/bin/env python3
"""Emission-inventory view of the classifier (TEPs vehicle types).

Two EF sets:
  * illustrative sweep: LDV 0.35, LCV 0.65, HGV = r * 0.35 g/km, r in 5..20
  * Tier-1 grounded (EMEP/EEA 2023 Table 3-6 g/kg fuel x typical fuel use):
    NOx g/km LDV 0.40 (petrol/diesel mix), LCV 1.00, HGV 6.50  (r ~ 16)
  * PM g/km  LDV 0.02, LCV 0.09, HGV 0.14
Scenarios:
  * VEDAI counts (urban: HGV = truck only; camping car/tractor dropped)
  * TEPs emission-mass shares (Ganji EPA 2023 slide): LDV 0.19, LCV 0.014, HGV 0.79
    -> total-bias simulation for a fleet whose truck class dominates the inventory.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from eval_grouped import GROUPS

EF_SWEEP = [(0.35, 0.65, 0.35 * r) for r in (5, 10, 15, 20)]
EF_NOX_T1 = (0.40, 1.00, 6.50)
EF_PM_T1 = (0.02, 0.09, 0.14)
TEPS_SHARES = (0.19, 0.014, 0.79)


def group_cm(cm6, urban=False):
    g = np.zeros((3, 3), dtype=float)
    names = list(GROUPS)
    cm6 = np.asarray(cm6)
    if urban:
        cm6 = cm6[[0, 1, 2, 3]][:, [0, 1, 2, 3]]
        GROUPS_U = {"LDV": [0], "LCV": [1, 2], "HGV": [3]}
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                g[i, j] = cm6[np.ix_(GROUPS_U[a], GROUPS_U[b])].sum()
        return g
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            g[i, j] = cm6[np.ix_(GROUPS[a], GROUPS[b])].sum()
    return g


def emission_metrics(g, ef):
    ef = np.asarray(ef, dtype=float)
    true_cnt = g.sum(1); pred_cnt = g.sum(0)
    true_em = (true_cnt * ef).sum(); pred_em = (pred_cnt * ef).sum()
    correct_em = sum(ef[i] * g[i, i] for i in range(3))
    return dict(capture=float(correct_em / max(true_em, 1e-9)),
                total_error=float((pred_em - true_em) / max(true_em, 1e-9)),
                hgv_count_ratio=float(pred_cnt[2] / max(true_cnt[2], 1e-9)),
                hgv_recall=float(g[2, 2] / max(true_cnt[2], 1e-9)))


def shares_metrics(g, shares, ef):
    """Total-bias simulation when true emission mass is split by `shares` (LDV, LCV, HGV)."""
    P = g / np.maximum(g.sum(1, keepdims=True), 1e-9)
    ef = np.asarray(ef, dtype=float)
    s = np.asarray(shares, dtype=float); s = s / s.sum()
    ratio = sum(s[i] * sum((ef[j] / ef[i]) * P[i, j] for j in range(3)) for i in range(3))
    capture = float(sum(s[i] * P[i, i] for i in range(3)))
    return dict(total_error=float(ratio - 1), capture=capture)


def main():
    data = {}
    for d in (1, 2, 4, 8):
        p = C.RESULTS / f"cnn_cv_d{d}.json"
        if p.exists():
            data[d] = json.loads(p.read_text())
    common = sorted(set.intersection(*[set(v["folds"].keys()) for v in data.values()]), key=int)
    out = {"common_folds": common, "ef_nox_tier1": EF_NOX_T1, "ef_pm_tier1": EF_PM_T1,
           "teps_emission_shares": TEPS_SHARES, "levels": {}}
    for d in sorted(data):
        cm6 = sum(np.array(data[d]["folds"][k]["confusion"]) for k in common)
        g_all = group_cm(cm6); g_urb = group_cm(cm6, urban=True)
        lvl = {"n_true_all": g_all.sum(1).astype(int).tolist(), "group_cm": g_all.astype(int).tolist(),
               "n_true_urban": g_urb.sum(1).astype(int).tolist(), "urban_group_cm": g_urb.astype(int).tolist()}
        for i, ef in enumerate(EF_SWEEP):
            lvl[f"nox_ratio_{[5, 10, 15, 20][i]}"] = emission_metrics(g_all, ef)
            lvl[f"urban_nox_ratio_{[5, 10, 15, 20][i]}"] = emission_metrics(g_urb, ef)
        lvl["urban_nox_tier1"] = emission_metrics(g_urb, EF_NOX_T1)
        lvl["urban_pm_tier1"] = emission_metrics(g_urb, EF_PM_T1)
        lvl["teps_share_nox_tier1"] = shares_metrics(g_urb, TEPS_SHARES, EF_NOX_T1)
        lvl["teps_share_pm_tier1"] = shares_metrics(g_urb, TEPS_SHARES, EF_PM_T1)
        out["levels"][str(d)] = lvl
    (C.RESULTS / "emission_weight.json").write_text(json.dumps(out, indent=1))

    print("URBAN FLEET (HGV = truck only); EF Tier-1 grounded NOx (LDV .40, LCV 1.0, HGV 6.5 g/km)")
    print("| GSD | truck recall | NOx capture | NOx bias | reported/actual trucks | TEPs-share NOx bias | TEPs-share capture |")
    print("|---|---|---|---|---|---|---|")
    for d in sorted(data):
        l = out["levels"][str(d)]
        m = l["urban_nox_tier1"]; t = l["teps_share_nox_tier1"]
        print(f"| {12.5*d:.0f} cm | {m['hgv_recall']:.2f} | {m['capture']:.2f} | {100*m['total_error']:+.1f}% | {m['hgv_count_ratio']:.2f} | "
              f"{100*t['total_error']:+.1f}% | {t['capture']:.2f} |")
    print()
    print("TEPs-share PM: ", {d: round(out['levels'][str(d)]['teps_share_pm_tier1']['total_error'], 3) for d in sorted(data)})


if __name__ == "__main__":
    main()
