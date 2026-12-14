"""Shared paths, class list and fold assignment for the vehicle-type project."""
import json, os
from pathlib import Path

BASE = Path(os.environ.get("VEHICLE_PROJECT", Path(__file__).resolve().parents[1]))
DATA = BASE / "data"
RAW = DATA / "vedai"                     # original VEDAI crops (VOC xml)
DS = DATA / "vedai_yolo"                 # YOLO-format detection dataset
CACHE = BASE / "cache"
RESULTS = BASE / "results"
RUNS = BASE / "runs"
MODELS = BASE / "models"
LOGS = BASE / "logs"
FOLDS = DATA / "folds.json"

CLASSES = ["car", "van", "pickup", "truck", "camping car", "tractor"]
NATIVE_GSD_CM = 12.5

for d in (CACHE, RESULTS, RUNS, MODELS, LOGS):
    d.mkdir(parents=True, exist_ok=True)


def get_folds():
    """image-level 5-fold assignment (stratified on class set), creates data/folds.json if missing."""
    if FOLDS.exists():
        return json.loads(FOLDS.read_text())
    import xml.etree.ElementTree as ET
    from collections import defaultdict
    import random
    records = {}
    for split in ("train", "val"):
        for p in (DS / "labels" / split).glob("*.txt"):
            img_id = p.stem
            classes = sorted({int(l.split()[0]) for l in p.read_text().splitlines() if l.strip()})
            records[img_id] = "+".join(map(str, classes)) or "empty"
    by = defaultdict(list)
    for k, s in records.items():
        by[s].append(k)
    rng = random.Random(0)
    fold_of, k = {}, 0
    for s in sorted(by):
        ids = sorted(by[s]); rng.shuffle(ids)
        for i in ids:
            fold_of[i] = k % 5; k += 1
    FOLDS.write_text(json.dumps(fold_of, indent=0))
    return fold_of
