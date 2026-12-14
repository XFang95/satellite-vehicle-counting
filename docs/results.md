# Vehicle type recognition from satellite imagery - results

## 1. Crop classifier (ConvNeXt-Tiny, 128px, 5-fold image-level CV, 12.5 cm/px)

- folds: 5; accuracy 0.964 +/- 0.004; **macro F1 0.790 +/- 0.047**
- pooled OOF: acc 0.964, macro F1 0.775

| class | n (OOF) | F1 (mean+/-std over folds) | recall (mean) | precision (mean) |
|---|---|---|---|---|
| car | 5948 | 0.98 +/- 0.00 | 0.98 | 0.98 |
| van | 124 | 0.71 +/- 0.06 | 0.72 | 0.70 |
| pickup | 203 | 0.66 +/- 0.04 | 0.64 | 0.68 |
| truck | 36 | 0.70 +/- 0.22 | 0.64 | 0.81 |
| camping car | 83 | 0.91 +/- 0.03 | 0.94 | 0.89 |
| tractor | 10 | 0.77 +/- 0.23 | 0.77 | 0.80 |

OOF confusion matrix (rows=true, cols=pred), order: car, van, pickup, truck, camping car, tractor
```
 5843    34    59     3     6     3
   32    90     0     2     0     0
   68     2   131     1     1     0
    4     3     4    22     3     0
    4     1     0     0    78     0
    3     0     0     0     0     7
```

## 2. Emission-relevant grouping (LDV=car, LCV=van+pickup, HGV=truck+camping car; tractor dropped)

- fold-mean macro F1 0.849; OOF macro F1 0.848; HGV recall (mean) 0.868
- OOF confusion: [[5843, 93, 9], [100, 223, 4], [8, 8, 103]]  (support [5945, 327, 119])

## 3. GSD ladder (same classifier, images downsampled to 25/50/100 cm/px)

| GSD | folds | acc | macro F1 | car F1 | van F1 | pickup F1 | truck F1 | camping car F1 | tractor F1 |
|---|---|---|---|---|---|---|---|---|---|
| 12 cm | 3 | 0.961 | 0.800 | 0.98 | 0.70 | 0.67 | 0.62 | 0.90 | 0.93 |
| 25 cm | 3 | 0.959 | 0.697 | 0.98 | 0.68 | 0.67 | 0.51 | 0.87 | 0.47 |
| 50 cm | 3 | 0.953 | 0.627 | 0.98 | 0.70 | 0.57 | 0.42 | 0.86 | 0.22 |
| 100 cm | 3 | 0.928 | 0.528 | 0.97 | 0.43 | 0.49 | 0.34 | 0.78 | 0.17 |

common folds: ['0', '1', '2']

## 4. Baseline: Handcrafted shape/geometry + HOG features, HistGradientBoosting (val split, single run)

- acc 0.952, macro F1 0.377; per-class F1: car 0.98, van 0.46, pickup 0.30, truck 0.00, camping car 0.52, tractor 0.00

## 4. Baseline: Frozen ImageNet features (MobileNetV3-Small) + logistic regression

- acc 0.930, macro F1 0.361; per-class F1: car 0.97, van 0.08, pickup 0.24, truck 0.33, camping car 0.55, tractor 0.00

## 5. YOLO detector - yolo11m_640

- epochs: 150; best epoch 98: P 0.801, R 0.445, mAP50 0.508, mAP50-95 0.330

## 5. YOLO detector - yolo11s_512

- epochs: 100; best epoch 51: P 0.718, R 0.490, mAP50 0.511, mAP50-95 0.331

## 6. Emission-relevant view (urban fleet, HGV = truck only; EF Tier-1 grounded NOx g/km: LDV 0.40, LCV 1.0, HGV 6.5)

folds pooled: ['0', '1', '2']; TEPs emission-mass shares (LDV, LCV, HGV): [0.19, 0.014, 0.79]

| GSD | truck recall | NOx capture (VEDAI counts) | NOx bias (VEDAI counts) | reported/actual trucks | NOx bias (TEPs shares) | capture (TEPs shares) |
|---|---|---|---|---|---|---|
| 12 cm | 0.55 | 0.92 | -1.7% | 0.70 | -31.3% | 0.63 |
| 25 cm | 0.56 | 0.92 | -0.6% | 0.83 | -31.3% | 0.64 |
| 50 cm | 0.56 | 0.91 | +0.3% | 1.00 | -30.4% | 0.64 |
| 100 cm | 0.40 | 0.88 | +1.3% | 0.87 | -40.2% | 0.51 |

