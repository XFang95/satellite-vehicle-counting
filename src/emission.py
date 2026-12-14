#!/usr/bin/env python3
"""Emission estimate from a vehicle-type count snapshot (illustrative, Tier-1 grounded).

Emission factors (g/km) come from EMEP/EEA Guidebook 2023 ch. 1.A.3.b.i-iv, Table 3-6
(g/kg fuel) multiplied by typical urban fuel use:
    NOx: LDV 0.40 (petrol/diesel mix), LCV 1.00, HGV 6.50
    PM : LDV 0.02, LCV 0.09, HGV 0.14
Use it only as an order-of-magnitude translation of counts into emission units.
"""
from config import CLASSES

GROUPS = {"LDV": ["car"], "LCV": ["van", "pickup"], "HGV": ["truck", "camping car"]}
EF_NOX = {"LDV": 0.40, "LCV": 1.00, "HGV": 6.50}     # g/km per vehicle
EF_PM = {"LDV": 0.02, "LCV": 0.09, "HGV": 0.14}       # g/km per vehicle


def estimate(counts):
    """counts: {class: n} -> dict with NOx / PM g per km of road shown in the image."""
    out = {"nox_g_per_km": 0.0, "pm_g_per_km": 0.0, "by_group": {}}
    for g, members in GROUPS.items():
        n = sum(int(counts.get(c, 0)) for c in members)
        out["by_group"][g] = {"count": n, "nox_g_per_km": round(n * EF_NOX[g], 2)}
        out["nox_g_per_km"] += n * EF_NOX[g]
        out["pm_g_per_km"] += n * EF_PM[g]
    out["nox_g_per_km"] = round(out["nox_g_per_km"], 2)
    out["pm_g_per_km"] = round(out["pm_g_per_km"], 3)
    return out
