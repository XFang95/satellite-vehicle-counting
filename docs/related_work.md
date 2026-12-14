# Related work / similar open-source projects (checked 2026-12-14)

Goal of that check: avoid rebuilding what exists. Summary: several projects detect/count
vehicles from satellite imagery, a few classify vehicle **type** on crops, but **none** open-source
a full pipeline that turns satellite images into **type-resolved counts tied to an emission
inventory**; the TRAQ `satellite` repo this project extends counts vehicles without types.

## Open-source projects

| project | what it does | relation to this repo |
|---|---|---|
| [MingZx8/satellite](https://github.com/MingZx8/satellite) (TRAQ, U of Toronto) | Google Static Maps download → DOTA-split → **RoI Transformer (AerialDetection)** → road mask (LSD + k-means width) → counts per road | direct predecessor; no vehicle types; its `epoch_12.pth` is our 2019 baseline |
| [obss/sahi](https://github.com/obss/sahi) | slicing inference for small objects with any detector | our `detect.py` tiling is a minimal version of this |
| [dingjiansw101/AerialDetection](https://github.com/dingjiansw101/AerialDetection) | DOTA oriented detection (RoI Transformer, etc.) | framework of the TRAQ baseline |
| [open-mmlab/mmrotate](https://github.com/open-mmlab/mmrotate) | rotated object detection toolbox | modern route for OBB training |
| [avanetten/yolt](https://github.com/avanetten/yolt), [simrdwn](https://github.com/avanetten/simrdwn) | multi-scale windowed satellite detection (darknet era) | historical |
| [azavea/raster-vision](https://github.com/azavea/raster-vision) | end-to-end geospatial DL framework | large-area processing |
| [LLNL/cowc](https://github.com/llnl/cowc) | car counting dataset + scripts (15 cm, point labels) | counting pretraining / baseline |
| [sparkyniner/DRISH-X](https://github.com/sparkyniner/DRISH-X-Satellite-powered-freight-intelligence-) | Sentinel-2 truck-traffic counting (browser) | free global imagery, large vehicles only (10 m) |
| [Chenxi1510/Vehicle-Perception-from-Satellite-Videos](https://github.com/Chenxi1510/Vehicle-Perception-from-Satellite-Videos) | satellite-video benchmark for tiny vehicle detection / counting / density (TPAMI 2024) | counting methods |
| [dftlab-yolo-vehiclecounting](https://github.com/department-for-transport/dftlab-yolo-vehiclecounting) (DfT, archived) | aerial vehicle counting | reference |

## Papers without public code (useful comparisons)

* **Sheehan et al. 2023, Remote Sensing 15(24):5709** — city-scale vehicle detection, Barcelona,
  WorldView-2/3, YOLOv3, precision 0.69 / recall 0.79, emission motivation; single vehicle class.
* **Liu et al. 2024, IEEE T-ITS 25(10)** — heavy-duty truck + container detection on SkySat 0.5 m
  (CenterNet + Mask R-CNN ensemble, OSM refinement).
* **Horsler et al. 2023 (arXiv 2312.10551)** — satellite → 15-min counts → AADT → GHG emissions
  by vehicle type (UK).
* **Ghosal et al. 2024 (arXiv 2410.19773)** — YOLO (v8–v10) + T-Rex → gridded vehicular emission
  inventory for WRF-Chem (counts only, no types).
* **Ganji, Zhang, Hatzopoulou 2022, TRC 141:103739** — traffic volume prediction from aerial
  imagery + sparse road counts; the baseline detector this repo compares against.
* **Blattner et al. 2021 (CCAI/ICML workshop)** — commercial vehicle detection from Sentinel-2.
* **Fisser et al. 2022, Remote Sensing 14(7):1595** — moving trucks on Sentinel-2 via multi-band
  temporal offset.
* **Luo et al. 2024, Sensors 24(23):7662 (Dense-TNT)** — satellite vehicle-type classification
  (sedan vs pickup, 0.73–0.81); no code released.
* Newer annotated datasets for type/OBB: **VME** (Scientific Data 2025), **UAV-OBB**, **K-Vehicles**
  (WACV 2026), **xView** (0.3 m WorldView-3, 8 truck sub-classes), **DOTA-v1.0** (small/large vehicle).

## Gap this repo targets

1. Open projects stop at one class or DOTA's coarse `small-vehicle` / `large-vehicle`.
2. No released pipeline joins **vehicle-type counts** to **emission factors** with an evaluation.
3. Here: 6-class type classifier (ConvNeXt crop model, 5-fold CV) + tiled YOLO detector +
   road-centreline assignment + Tier-1 emission translation + head-to-head with the 2019 TRAQ
   RoI Transformer baseline.
