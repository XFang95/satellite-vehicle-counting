#!/usr/bin/env python3
"""Download a satellite/aerial image from the Google Static Maps API and stitch tiles.

Mirrors the TRAQ (U of Toronto) `satellite` project approach: Google Static Maps, zoom 19,
scale 2, 640x640 requests stitched into a larger image.  Requires a Google Maps API key:

    export GOOGLE_MAPS_API_KEY=...

CLI:
    python src/download_tiles.py --lat 43.6594 --lon -79.3545 --zoom 19 --scale 2 \
        --width 1280 --height 1280 --out data/toronto.png
"""
import argparse, io, math, os, time, urllib.request, urllib.error
from PIL import Image

EARTH_CIRCUMFERENCE_M = 40075016.686


def gsd_m(lat, zoom=19, scale=2):
    """Ground sample distance in metres per pixel for Google Static Maps tiles."""
    return 156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom) / scale


def _offset(lat, lon, d_north_m, d_east_m):
    dlat = d_north_m / 111320.0
    dlon = d_east_m / (111320.0 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def _fetch(lat, lon, zoom, scale, key, size=640):
    url = (f"https://maps.googleapis.com/maps/api/staticmap?center={lat:.7f},{lon:.7f}"
           f"&zoom={zoom}&size={size}x{size}&scale={scale}&maptype=satellite&key={key}")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            return Image.open(io.BytesIO(data)).convert("RGB")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 * (attempt + 1)); continue
            raise RuntimeError(f"Google Static Maps HTTP {e.code}: {e.reason}") from e
    raise RuntimeError("Google Static Maps request failed")


def download_image(lat, lon, out_path, width=1280, height=1280, zoom=19, scale=2, key=None):
    """Download a width x height pixel satellite image centred on (lat, lon)."""
    key = key or os.environ.get("GOOGLE_MAPS_API_KEY")
    if not key:
        raise SystemExit("Set GOOGLE_MAPS_API_KEY (Google Maps Static API key) or pass --key")
    tile_px = 640 * scale
    nx, ny = math.ceil(width / tile_px), math.ceil(height / tile_px)
    tile_m = 156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom) * 640  # ground size of one request
    canvas = Image.new("RGB", (nx * tile_px, ny * tile_px))
    for i in range(nx):
        for j in range(ny):
            dx = (i - (nx - 1) / 2) * tile_m
            d_north = -(j - (ny - 1) / 2) * tile_m      # row 0 is north
            tlat, tlon = _offset(lat, lon, d_north, dx)
            canvas.paste(_fetch(tlat, tlon, zoom, scale, key), (i * tile_px, j * tile_px))
    x0 = (nx * tile_px - width) // 2
    y0 = (ny * tile_px - height) // 2
    img = canvas.crop((x0, y0, x0 + width, y0 + height))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)
    return dict(path=out_path, width=img.width, height=img.height, zoom=zoom, scale=scale,
                gsd_m=gsd_m(lat, zoom, scale), lat=lat, lon=lon)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True); ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--zoom", type=int, default=19); ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--out", required=True); ap.add_argument("--key", default=None)
    a = ap.parse_args()
    print(download_image(a.lat, a.lon, a.out, a.width, a.height, a.zoom, a.scale, a.key))


if __name__ == "__main__":
    main()
