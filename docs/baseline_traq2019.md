# Head-to-head: TRAQ 2019 RoI Transformer vs this repo's YOLO11 detector (VEDAI val)

## The baseline (from `MingZx8/satellite`)

* Detector: **Faster R-CNN + RoI Transformer, ResNet-50 FPN, 1x schedule, DOTA-v1.0** —
  `AerialDetection` config `faster_rcnn_RoITrans_RoITransformer` (`configs/DOTA/faster_rcnn_RoITrans_r50_fpn_1x_dota.py`),
  checkpoint `epoch_12.pth` (422 MB, Google Drive link in that repo).
* Classes used: DOTA `small-vehicle` (index 4 in its CLASSES tuple) and `large-vehicle` (5).
  Filter: polygon area > 440 px².
* Imagery in the original repo: Google Static Maps, `zoom=19, scale=2` → ≈0.108 m/px at Toronto
  (`convert.get_scale`); 640×640 API tiles stitched to 1280×1280, split to 1024×1024 (gap 200).
* The TRC 2022 paper reports mAP 0.798–0.808 for this detector **on its own Google imagery**;
  the repository has no fine-tuning scripts (the DOTA checkpoint is used as-is).

## How we ran the checkpoint on VEDAI val

The original stack (AerialDetection, mmdetection 1.0rc, PyTorch 1.3, mmcv 0.2, CUDA 10) does not
build here, so the same `epoch_12.pth` was hosted in **mmrotate 0.3.4 + mmdet 2.28.2 + mmcv-full 1.7.2 +
torch 1.13.1 (CPU), Python 3.10**:

* 356 tensors: 354 loaded 1:1 by name after moving the heads
  (`bbox_head.*` → `roi_head.bbox_head.0.*`, `rbbox_head.*` → `roi_head.bbox_head.1.*`);
  `fc_cls` rows rotated because the 2019 checkpoint stores background in slot 0 (15 classes in slots
  1..15) while mmdet 2.x expects background last; stage-1 `fc_reg` (16×5 → 15×5) copied class-wise.
* Model config revised to the mmrotate `oc` variant matching the 2019 `oc` coders
  (`DeltaXYWHAHBBoxCoder`/`DeltaXYWHAOBBoxCoder`: `norm_factor=None, edge_swap=False, proj_xy=False`),
  `angle_version='oc'`, test cfg `score_thr=0.05`, rotated NMS `iou_thr=0.1`.
* Visual check on a 1024×1024 mosaic of 16 VEDAI tiles: detections that pass threshold sit on cars
  with correct orientation. Adding the 2019 `RboxSingleRoIExtractor` enlarge factors
  (w×1.2, h×1.4) did not change AP50 (0.18 vs 0.17 on a 40-image subset), so we kept the plain variant.

## Protocol (identical for both models)

* Images: the 399 VEDAI val crops (`data/vedai_yolo/images/val`, 256×256, 12.5 cm/px), 1311 GT boxes.
* 2-class mapping: `small-vehicle` = car, van, pickup; `large-vehicle` = truck, camping car;
  tractor dropped (both GT and predictions).
* AP50: VOC-style, all-point interpolation, IoU 0.5, greedy matching per image (`src/eval_ap.py`);
  both models evaluated zero-shot on VEDAI (no fine-tuning for either on this split).

## Results

| model | small-vehicle AP50 | large-vehicle AP50 | mAP50 | detections ≥0.5 |
|---|---|---|---|---|
| **TRAQ 2019 RoI Transformer** (DOTA checkpoint, zero-shot on VEDAI) | 0.201 | 0.002 | **0.102** | 194 (GT 1311) |
| YOLO11s, 512 px, 100 ep (this repo) | 0.926 | 0.390 | **0.658** | — |
| YOLO11m, 640 px, 150 ep (this repo) | 0.934 | 0.517 | **0.725** | 1358 (conf 0.5) |

For reference, the 6-class ultralytics mAP50 of the same detectors is 0.511 (11s@512) / 0.508 (11m@640) —
the 2-class numbers above are higher because merging classes and dropping the ultra-rare tractor
removes the classes that drag the 6-class mean down.

## Reading of the result

* Same data, same metric: **a detector trained on the target data (YOLO11) beats the 2019
  DOTA-pretrained RoI Transformer by a wide margin** (mAP50 0.66–0.73 vs 0.10; small-vehicle AP50
  0.93 vs 0.20).
* The 0.102 number is *zero-shot* transfer of the 2019 checkpoint to VEDAI: it is not what the
  TRC 2022 paper reports on Google imagery (0.798–0.808), and the old framework cannot be
  fine-tuned here, so the comparison favours this repo. The point of the table is the size of the
  gap between a generic DOTA checkpoint and an in-domain trained detector — not that the 2019
  model is "0.10 accurate" on its own data.
* Only two vehicle types exist in the baseline; the 6-class type split (`car, van, pickup, truck,
  camping car, tractor`) and the LDV/LCV/HGV emission grouping exist only in this repo.

Raw data: `docs/compare_headtohead.json`; evaluator: `src/eval_ap.py`.
