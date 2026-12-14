#!/usr/bin/env python3
"""Assign detected vehicles to road centrelines (simplified version of the TRAQ
`satellite` counting step: counts per road rather than one count per image).

Inputs
  --detections  <tag>_detections.csv written by pipeline.py
  --geo         geo.json written by pipeline.py when the image came from download_tiles.py
  --roads       centreline file: GeoJSON (LineString/MultiLineString, EPSG:4326) or .shp (needs geopandas)
  --max-dist    max distance (metres) from a detection centre to a centreline to be assigned

Output: CSV with road id -> counts per vehicle class.
"""
import argparse, csv, json, math, sys
from collections import defaultdict

from shapely.geometry import shape, LineString, Point, MultiLineString


def load_lines(path):
    """-> list of (road_id, LineString in lon/lat)."""
    out = []
    if path.lower().endswith(".shp"):
        import geopandas as gpd
        g = gpd.read_file(path)
        if g.crs is not None and g.crs.to_epsg() != 4326:
            g = g.to_crs(4326)
        for i, row in g.iterrows():
            geom = row.geometry
            rid = str(row.get("id") or row.get("road_id") or row.get("fid") or i)
            if geom is None: continue
            if isinstance(geom, LineString): out.append((rid, geom))
            elif isinstance(geom, MultiLineString):
                for part in geom.geoms: out.append((rid, part))
        return out
    gj = json.load(open(path))
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    for i, f in enumerate(feats):
        geom = shape(f["geometry"])
        props = f.get("properties") or {}
        rid = str(props.get("id", props.get("road_id", props.get("name", i))))
        if isinstance(geom, LineString): out.append((rid, geom))
        elif isinstance(geom, MultiLineString):
            for part in geom.geoms: out.append((rid, part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detections", required=True); ap.add_argument("--geo", required=True)
    ap.add_argument("--roads", required=True); ap.add_argument("--max-dist", type=float, default=20.0)
    ap.add_argument("--out", default="counts_by_road.csv"); ap.add_argument("--geo-out", default=None)
    a = ap.parse_args()

    geo = json.load(open(a.geo))
    lat0, lon0, gsd = geo["lat"], geo["lon"], geo["gsd_m"]
    W, H = geo["width"], geo["height"]
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))

    def to_local(lon, lat):
        return ((lon - lon0) * m_per_deg_lon, (lat - lat0) * m_per_deg_lat)

    lines = load_lines(a.roads)
    local = [(rid, LineString([to_local(x, y) for x, y in ln.coords]), ln) for rid, ln in lines]

    counts = defaultdict(lambda: defaultdict(int))
    with open(a.detections) as fh:
        for row in csv.DictReader(fh):
            cx = (float(row["x1"]) + float(row["x2"])) / 2.0
            cy = (float(row["y1"]) + float(row["y2"])) / 2.0
            xm = (cx - W / 2.0) * gsd; ym = -(cy - H / 2.0) * gsd
            p = Point(xm, ym)
            best, best_d = None, 1e9
            for rid, ln_m, _ in local:
                d = ln_m.distance(p)
                if d < best_d: best, best_d = rid, d
            rid = best if best_d <= a.max_dist else "unassigned"
            counts[rid][row["class"]] += 1
    classes = sorted({c for v in counts.values() for c in v})
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["road_id"] + classes + ["total"])
        for rid, v in sorted(counts.items(), key=lambda kv: -sum(kv[1].values())):
            w.writerow([rid] + [v.get(c, 0) for c in classes] + [sum(v.values())])
    print("written", a.out, "roads:", len(counts))


if __name__ == "__main__":
    main()
