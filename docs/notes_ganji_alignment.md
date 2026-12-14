# Aligning the classifier with Ganji / TEPs goals

## What the TEPs workflow needs from imagery (Ganji, U of Toronto, TRAQ group)

From "Traffic volume prediction using aerial imagery and sparse data from road counts"
(TRC 2022, Ganji, Zhang, Hatzopoulou) and the EPA 2023 TEPs talks:

1. Google aerial images per road segment -> CNN vehicle detection -> **vehicle count** per
   image timestamp, used as a short-term count.
2. Counts merged with long-term stations (PRTCS pattern recognition, SVR, regression
   kriging) -> **AADT** for every road.
3. Emission module multiplies VKT by **vehicle-type emission factors**; the vehicle types in
   the TEPs emission calculator are exactly four:
   * Passenger Car / Truck
   * Commercial Vans & Pick Ups
   * Light Commercial Trucks
   * Heavy Commercial Trucks
4. Emission inventory (NOx / PM2.5 by road) -> air-quality models (LUR/ANN) and NO2
   backcasting with mobile monitoring.
   (Related: Horsler et al. 2023 arXiv:2312.10551, satellite -> counts -> AADT -> GHG by
   vehicle type; Ganji et al. 2020 ES&T built-environment image features -> NO2.)

So the type classifier only creates value if it improves the **type-resolved VKT** that goes
into step 3 — and the cost of an error is proportional to that class's emission factor.

## Where our current results stand

Native GSD 12.5 cm, ConvNeXt-Tiny on crops, 5-fold image-level CV:

* 6-class: acc 0.964, macro F1 0.790 (car .98 / van .71 / pickup .66 / truck .70 /
  camping car .91 / tractor .77)
* 3 emission groups (LDV=car, LCV=van+pickup, HGV=truck+camping car): macro F1 0.848,
  HGV recall 0.87
* Emission-weighted (`src/emission_weight.py`, urban fleet where HGV = truck only,
  NOx EF ratio HGV/LDV = 10): **NOx mass captured 0.90**, but **trucks reported at only
  0.70x their true count** (truck recall 0.55) — i.e. a single-image urban inventory would
  understate truck NOx/PM unless counts are confusion-corrected.
* GSD ladder (3 common folds, macro F1): 12.5 cm 0.80 -> 25 cm 0.70 -> 50 cm 0.63 ->
  100 cm 0.53. Per-class recall shows the real story: truck .64 -> .47 -> .43 -> .29,
  van/pickup fall slower, car stays .96-.98. The 3-class aggregate stays high only because
  VEDAI's HGV group is dominated by big camping cars (easy), not trucks.

## Gaps between our setup and the TEPs use case (prioritised)

| P | gap | why it matters | concrete action |
|---|---|---|---|
| P0 | **Domain**: VEDAI is 12.5 cm Utah aerial; TEPs uses Google Maps zoom 18/19 (~0.3-0.6 m/px, JPEG, different season/light) | our 25-50 cm rows are the relevant regime, but zero-shot transfer is untested | request ~500 labelled vehicles (or 20-50 road-segment tiles) of their Toronto Google imagery; look at zoom 19 vs 20 per class. Quick proxy: xView (0.3 m WorldView-3) trucks/cars |
| P0 | **Taxonomy**: VEDAI has no "Light Commercial Truck"; its `truck` mixes light box trucks and heavy trucks | TEPs splits LCT vs HGV; HGV has the largest EF | write a 4-class labelling protocol (PC / CV&P / LCT / HGV + other) with length hints; relabel VEDAI trucks and the Toronto sample |
| P0 | **Truck sample size**: 36 trucks total (20 in the 3-fold ladder) | truck recall ±0.2; it is the emission-critical class | add trucks from xView/DOTA or targeted labelling; oversample 5x |
| P1 | **Metric**: mAP / macro-F1 hides the emission-relevant error | a 30% HGV undercount is the number the inventory feels | report emission-weighted capture + HGV count ratio per GSD (script already produces it) |
| P1 | **Uncertainty**: hard labels only | TEPs merges counts into kriging/SVR; uncertainties should propagate | output calibrated probabilities (temperature scaling), give TEPs a Monte-Carlo hook |
| P1 | **Time of day**: type mix is diurnal (trucks at night/off-peak) | image timestamps are one snapshot; the day-to-year coefficient is built on totals | type-specific temporal expansion factors instead of one coefficient for all vehicles |
| P2 | **Geometry**: [1] already outputs length/width; we classify from pixels alone | size alone separates LCV/HGV well (our seg medians: car 3.1 m, van 4.3, pickup 5.2, truck 5.1, camper 6.1) | fuse geometry into the classifier head (logits + MLP on [L, W, aspect]) and report length error (also objective 1) |
| P2 | **Oriented boxes**: AABB overestimates length for oblique cars | length accuracy objective; dense scenes | VEDAI's original annotations carry 4 corners (dropped in our VOC copy) -> YOLO11s-OBB |
| P2 | **Cross-city**: 5-fold CV is inside one city | TEPs runs on multiple cities | leave-one-city-out (COWC has 6 cities; xView global) |

## Questions/asks for Arman

1. Exact definitions + emission-factor table behind the 4 vehicle types (MOVES/COPERT version,
   speed dependency), so the emission-weighted metric uses his EFs.
2. Which Google zoom level / GSD they actually use per city, and whether imagery date is known.
3. A small labelled sample of their Google tiles (with timestamps) — needed for the domain test.
4. Whether their pipeline currently assumes a fixed type split (e.g. from registration data)
   instead of classifying, and how sensitive their inventory is to HGV share.
