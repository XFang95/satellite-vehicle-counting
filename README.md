# satellite-vehicle-counting

Vehicle **detection → type classification → counting** from satellite / aerial imagery,
extending the TRAQ (University of Toronto) [`satellite`](https://github.com/MingZx8/satellite)
pipeline (which counts vehicles but does not tell them apart) with emission-relevant vehicle types.

```
image (Google Static Maps / any aerial tile)
        │
        ├─ download_tiles.py   Google Static Maps zoom/scale → stitched image + GSD
        ├─ detect.py           YOLO tiled detection (1024 px tiles, 200 px overlap, NMS)   [+ SAHI-compatible]
        ├─ count_vehicles.py   ConvNeXt-Tiny crop classifier (8-way rotation/flip TTA)
        ├─ pipeline.py         counts per class → JSON / CSV / annotated image
        ├─ road_assign.py      detections → nearest road centreline → counts per road
        └─ emission.py         illustrative Tier-1 NOx / PM per km from the counts
```

Vehicle classes (VEDAI taxonomy): `car, van, pickup, truck, camping car, tractor`
plus emission grouping `LDV = car`, `LCV = van+pickup`, `HGV = truck+camping car`
(`src/eval_grouped.py`), matching the four vehicle types used by the TEPs emission calculator
(Passenger Car/Truck, Commercial Vans & Pick Ups, Light/Heavy Commercial Trucks).

## Repo layout

```
src/
  download_tiles.py    Google Static Maps download + stitching (zoom 19 / scale 2 default; GSD helper)
  detect.py            tiled YOLO inference + class-aware NMS
  count_vehicles.py    ConvNeXt crop classifier, TTA, single-image counting
  pipeline.py          end-to-end CLI: image|lat/lon -> counts (JSON/CSV) + annotated image
  road_assign.py       assign detections to road centrelines (GeoJSON / shapefile)
  emission.py          Tier-1-grounded NOx/PM estimate from counts
  config.py            paths, classes, image-level 5-fold assignment
  prepare_vedai.py     VEDAI -> YOLO dataset (dedup: the shipped split leaks 60 duplicate images)
  crops.py             crop cache (box + 45 % margin, 128 px)
  train_crops_cnn.py   ConvNeXt-Tiny k-fold classifier; --down 1|2|4|8 = GSD ladder 12.5/25/50/100 cm
  train_shape_clf.py   handcrafted shape/geometry/HOG baseline (HistGradientBoosting)
  shape_features.py    Otsu -> minAreaRect -> canonical 64x32 warp -> geometry + HOG + symmetry feats
  conf_sweep.py        confidence-threshold sweep for counting (bias / MAE / exact-match)
  eval_grouped.py      6 classes -> LDV/LCV/HGV emission groups
  emission_weight.py   confusion matrix -> NOx/PM capture, HGV count bias, TEPs-share scenario
  make_report.py       results/*.json + YOLO runs -> docs/results.md
docs/
  results.md, notes_ganji_alignment.md, public_info_substitutes.md, related_work.md
data/                  (not in git) VEDAI raw + YOLO dataset, folds.json
models/ cache/ runs/   (not in git) weights, crop caches, ultralytics runs
```

## Quick start (inference)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# weights: download from the GitHub Release "v0.1-weights"
#   yolo11m_best.pt            -> models/yolo11m_best.pt        (detector, 6 classes)
#   convnext_tiny_d1_fold*.pt  -> models/                       (classifier, 5 folds)

python src/pipeline.py --source some_tile.jpg --out results/demo --emission
python src/pipeline.py --lat 43.6594 --lon -79.3545 --zoom 19 --scale 2 --out results/toronto   # needs GOOGLE_MAPS_API_KEY
python src/pipeline.py --source data/images --csv results/counts.csv --out results/batch
```

Output: `<tag>_annotated.jpg`, `<tag>_counts.json`, `<tag>_detections.csv` (pixel boxes,
class, conf), optional per-image emission estimate. With `geo.json` + a centreline file:

```bash
python src/road_assign.py --detections results/toronto/download_detections.csv \
    --geo results/toronto/geo.json --roads centrelines.geojson --out counts_by_road.csv
```

## Training / evaluation

```bash
python src/prepare_vedai.py                       # data/vedai -> data/vedai_yolo (image-level 5 folds)
python src/train_crops_cnn.py --epochs 20 --folds 0,1,2,3,4           # classifier, native GSD
python src/train_crops_cnn.py --down 2 --epochs 20 --folds 0,1,2     # GSD ladder (4 = 50 cm, 8 = 100 cm)
yolo detect train data=data/vedai_yolo/data.yaml model=yolo11m.pt epochs=150 imgsz=640 batch=16
python src/count_vehicles.py --eval-counts        # counting accuracy on the val split
python src/conf_sweep.py --tag yolo11m_640 --imgsz 640
python src/eval_grouped.py cnn_cv_d1.json && python src/emission_weight.py && python src/make_report.py
```

## Results (VEDAI, 12.5 cm/px, 6 classes; full tables in `docs/results.md`)

| model | metric |
|---|---|
| ConvNeXt-Tiny crop classifier, 5-fold image-level CV | acc 0.964, macro F1 **0.790** (car .98, van .71, pickup .66, truck .70, camping .91) |
| — grouped LDV/LCV/HGV (TEPs classes) | macro F1 0.848, HGV recall 0.87 |
| handcrafted shape + HOG + GBDT | acc 0.95, macro F1 0.38 |
| frozen MobileNetV3 + logistic regression | acc 0.93, macro F1 0.36 |
| YOLO11s detector, 512 px, 100 ep | mAP50 0.511 (car .93, van .67, pickup .68, truck .19, camping .51) |
| YOLO11m detector, 640 px, 150 ep | mAP50 0.508 (car .93, van .74, pickup .62, truck .16, camping .58); big-4 classes avg ~0.70 |
| counting, YOLO11m, conf 0.60 | total bias -0.8 %, MAE 0.41 veh/img, exact per-class count 66 %, within ±1 vehicle 93 % |
| counting, YOLO11s, conf 0.60 | total bias 0 %, MAE 0.42 veh/img, exact 64 %, within ±1 vehicle 94 % |
| GSD ladder (macro F1) | 12.5 cm 0.80 → 25 cm 0.70 → 50 cm 0.63 → 100 cm 0.53 (truck recall .64→.29) |

Emission-relevant view (`src/emission_weight.py`, Tier-1 EFs, TEPs emission-mass shares 0.19/0.014/0.79):
naively feeding the classifier's type counts into the TEPs calculator biases total NOx by ≈ −31 %
(trucks under-reported at 0.70× their true count, truck recall 0.55); correctable with
confusion-matrix reweighting.

## Baseline: TRAQ 2019 RoI Transformer on the same VEDAI split

`MingZx8/satellite` uses AerialDetection's **Faster R-CNN + RoI Transformer (R50-FPN, 1x, DOTA)**
checkpoint `epoch_12.pth` (Google Drive, 422 MB), Google Static Maps zoom 19 + scale 2
(≈0.108 m/px at Toronto), and reads only DOTA `small-vehicle` / `large-vehicle`.
We loaded that exact checkpoint into mmrotate (`src/traq2019_host.py`) and ran both models on the
same 399 VEDAI val images with the same 2-class mapping (small = car/van/pickup,
large = truck/camping car) and the same AP50 protocol (`src/eval_ap.py`):

| model | small-vehicle AP50 | large-vehicle AP50 | mAP50 |
|---|---|---|---|
| TRAQ 2019 RoI Transformer (DOTA checkpoint, zero-shot on VEDAI) | 0.201 | 0.002 | 0.102 |
| YOLO11s, 512 px, 100 ep (this repo) | 0.926 | 0.390 | 0.658 |
| YOLO11m, 640 px, 150 ep (this repo) | 0.934 | 0.517 | 0.725 |

The 0.102 is zero-shot transfer (the 2019 framework cannot be fine-tuned here) and the paper's
0.798-0.808 refers to Google zoom-19 imagery, so read this as "in-domain trained detector vs a
generic 2019 DOTA checkpoint", not as the baseline's own accuracy. Details, class-row remapping
and caveats: `docs/baseline_traq2019.md`.

## Data

* **VEDAI** (Razakarivony & Jurie 2016), colour, 12.5 cm/px, 256×256 crops, Utah AGRC. The HF/VOC copy
  used here has axis-aligned boxes only; the original annotations (4 corners, orientation) are at
  `downloads.greyc.fr/vedai/`.
* Emission factors: EMEP/EEA Guidebook 2023 ch. 1.A.3.b.i-iv, Tier 1 (g/kg fuel × typical fuel use).

## Attribution

* Counting-on-roads workflow and Google Static Maps recipe follow TRAQ's
  [`satellite`](https://github.com/MingZx8/satellite) (Ganji, Zhang, Hatzopoulou; U of Toronto),
  which in turn builds on [AerialDetection](https://github.com/dingjiansw101/AerialDetection)
  (RoI Transformer) and LSD road-width estimation.
* Tiling is a compact re-implementation of the SAHI idea ([obss/sahi](https://github.com/obss/sahi))
  for the YOLO detector; swap in SAHI if you need its full feature set.

## License

MIT (see LICENSE).
