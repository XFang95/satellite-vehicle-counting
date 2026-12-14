import json, sys, numpy as np
sys.path.insert(0, '/tmp/mmr_src')
from eval_ap import report, load_gt_from_labels

LABEL_DIR = '/tmp/ved_val/all'
VAL = sorted(f[:-4] for f in __import__('os').listdir(LABEL_DIR) if f.endswith('.jpg'))
# VEDAI index: 0 car, 1 van, 2 pickup, 3 truck, 4 camping car, 5 tractor
# DOTA mapping: small = car, van, pickup ; large = truck, camping car ; tractor dropped
MAP = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}
gt = load_gt_from_labels(LABEL_DIR, MAP, VAL)
print('GT boxes:', sum(len(v) for v in gt.values()), 'images', len(gt))

# --- his model: TRAQ 2019 RoI Transformer (DOTA-pretrained) ---
traq = json.load(open('/tmp/traq_preds_val.json'))
tq = {}
for img, dets in traq.items():
    rows = []
    for cx, cy, w, h, th, sc, cls in dets:
        pts = [(cx + dx, cy + dy) for dx, dy in
               [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]]
        c, s = np.cos(th), np.sin(th)
        xs = [cx + (x - cx) * c - (y - cy) * s for x, y in pts]
        ys = [cy + (x - cx) * s + (y - cy) * c for x, y in pts]
        rows.append((0 if cls == 4 else 1, min(xs), min(ys), max(xs), max(ys), sc))
    tq[img] = rows
r_tq = report(gt, tq)
print('TRAQ2019: mAP50 %.3f | small %.3f (n=%d) | large %.3f (n=%d)' % (
    r_tq['mAP50'], r_tq['small-vehicle']['ap50'] or -1, r_tq['small-vehicle']['n_gt'],
    r_tq['large-vehicle']['ap50'] or -1, r_tq['large-vehicle']['n_gt']))

# --- ours: YOLO11m (6 classes -> 2 classes) ---
ym = json.load(open('/tmp/yolo11m_preds_val.json'))
YMAP = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}
yd = {}
for img, rows in ym.items():
    yd[img] = [(YMAP[int(c)], x1, y1, x2, y2, s) for x1, y1, x2, y2, s, c in rows if int(c) in YMAP]
r_y = report(gt, yd)
print('YOLO11m : mAP50 %.3f | small %.3f | large %.3f' % (r_y['mAP50'], r_y['small-vehicle']['ap50'], r_y['large-vehicle']['ap50']))

# --- YOLO11s ---
ys = json.load(open('/tmp/yolo11s_preds_val.json')) if __import__('os').path.exists('/tmp/yolo11s_preds_val.json') else None
if ys:
    yd2 = {}
    for img, rows in ys.items():
        yd2[img] = [(YMAP[int(c)], x1, y1, x2, y2, s) for x1, y1, x2, y2, s, c in rows if int(c) in YMAP]
    r_s = report(gt, yd2)
    print('YOLO11s : mAP50 %.3f | small %.3f | large %.3f' % (r_s['mAP50'], r_s['small-vehicle']['ap50'], r_s['large-vehicle']['ap50']))

out={'traq2019': r_tq, 'yolo11m': r_y}
if ys: out['yolo11s'] = r_s
json.dump(out, open('/tmp/compare_headtohead.json', 'w'), indent=1)
