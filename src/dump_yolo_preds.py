"""Dump YOLO predictions on the val split (low conf) to a json: {img: [[x1,y1,x2,y2,score,cls],...]}"""
import glob, json, os, sys
from ultralytics import YOLO

yolo_w = sys.argv[1] if len(sys.argv) > 1 else r"runs\yolo11m_640\weights\best.pt"
out_p = sys.argv[2] if len(sys.argv) > 2 else r"results\yolo11m_preds_val.json"
imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 640
model = YOLO(yolo_w)
out = {}
files = sorted(glob.glob(r"data\vedai_yolo\images\val\*.jpg"))
for i, f in enumerate(files):
    name = os.path.splitext(os.path.basename(f))[0]
    r = model.predict(f, imgsz=imgsz, conf=0.02, iou=0.5, device=0, verbose=False)[0]
    rows = []
    if r.boxes is not None and len(r.boxes):
        xy = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy(); cl = r.boxes.cls.cpu().numpy()
        for b, s, c in zip(xy, cf, cl):
            rows.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), int(c)])
    out[name] = rows
    if (i + 1) % 50 == 0:
        print(i + 1, len(files), flush=True)
json.dump(out, open(out_p, "w"))
print("saved", out_p, len(out), "images", sum(len(v) for v in out.values()), "boxes")
