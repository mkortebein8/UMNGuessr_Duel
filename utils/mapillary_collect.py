#!/usr/bin/env python3
"""Mapillary collector: tile metadata -> filtered download -> dataset CSV.

Three steps, each resumable:

  1. metadata  Fetch vector tiles for a bounding box and write metadata.csv
               (no images are downloaded). Whole tiles are stored, so you can
               rerun with a different bbox in the same --out folder and later
               choose a sub-area at download time. Use it to audit coverage.
  2. download  Read metadata.csv, optionally filter and thin it, then download
               1024 px thumbnails. Also records both Mapillary positions.
  3. export    Write dataset.csv with image_path, lat, lng (+ extra columns).

Token (never stored in the repo): set the MAPILLARY_TOKEN environment variable,
or put the token alone in ~/.config/mapillary/token (or pass --token-file).

Examples:
  export MAPILLARY_TOKEN='MLY|...'
  python mapillary_collect.py metadata --out data/mapillary
  python mapillary_collect.py download --out data/mapillary \
      --bbox -93.255,44.965,-93.215,44.985 --min-spacing-m 3
"""
import argparse
import asyncio
import csv
import json
import logging
import math
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import mercantile

try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    tqdm = None

# ----------------------------------------------------------------- config ---
ZOOM = 14  # Mapillary's image layer is only served at zoom 14
TILE_LAYER = "image"
TILE_URL = "https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}"
GRAPH_URL = "https://graph.mapillary.com/{image_id}"
THUMB_FIELD = "thumb_1024_url"
GRAPH_FIELDS = f"{THUMB_FIELD},geometry,computed_geometry"

# Twin Cities metro. Far larger than the campus: use metadata mode first.
DEFAULT_BBOX = (-93.538971, 44.752585, -92.791901, 45.210101)
DEFAULT_OUT = r"data\images"
DEFAULT_TOKEN_FILE = r"C:\Users\gall0487\Desktop\UMNGuessr_Duel\data\token"

META_FIELDS = ["image_id", "sequence_id", "lat", "lng", "captured_at",
               "captured_date", "compass_angle", "is_pano", "tile"]
DATASET_FIELDS = ["image_path", "lat", "lng", "image_id", "sequence_id",
                  "captured_at", "compass_angle", "pos_source",
                  "orig_lat", "orig_lng", "comp_lat", "comp_lng", "source"]

RETRY_STATUS = {429, 500, 502, 503, 504}
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")  # ids become file names: keep them tame

log = logging.getLogger("mapillary")
_SECRET = ""


class AuthError(RuntimeError):
    pass


# ---------------------------------------------------------------- secrets ---
def redact(text):
    return text.replace(_SECRET, "***") if _SECRET else text


class RedactFilter(logging.Filter):
    """Make sure the token can never end up in the console or the log file."""

    def filter(self, record):
        record.msg = redact(record.getMessage())
        record.args = ()
        return True


def load_token(token_file):
    global _SECRET
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        path = Path(token_file or DEFAULT_TOKEN_FILE).expanduser()
        if path.is_file():
            lines = path.read_text().strip().splitlines()
            token = lines[0].strip() if lines else ""
    if not token:
        sys.exit("No Mapillary token found. Set MAPILLARY_TOKEN, or put the token "
                 f"in {DEFAULT_TOKEN_FILE} (or pass --token-file).")
    _SECRET = token
    return token


def setup_logging(out):
    out.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handlers = [logging.StreamHandler(), logging.FileHandler(out / "collect.log")]
    log.setLevel(logging.INFO)
    for h in handlers:
        h.setFormatter(fmt)
        h.addFilter(RedactFilter())
        log.addHandler(h)


# ------------------------------------------------------------------- http ---
def _retry_wait(resp, attempt):
    try:
        return min(120.0, float(resp.headers["Retry-After"]))
    except (KeyError, ValueError):
        return min(60.0, 2.0 ** attempt * 2)


async def http_get(session, url, *, headers=None, params=None, tries=5):
    """GET with retry on 429/5xx. Returns (status, body) or (None, None)."""
    for attempt in range(tries):
        try:
            async with session.get(url, headers=headers, params=params) as resp:
                if resp.status in RETRY_STATUS:
                    wait = _retry_wait(resp, attempt)
                    log.warning("HTTP %s from %s; retrying in %.0fs",
                                resp.status, resp.host, wait)
                    await asyncio.sleep(wait)
                    continue
                return resp.status, await resp.read()
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.warning("Request error (%s): %s", type(exc).__name__, exc)
            await asyncio.sleep(2 ** attempt)
    return None, None


def check_auth(status, body):
    if status in (401, 403) or (status == 400 and body and b"OAuth" in body):
        raise AuthError("Mapillary rejected the access token (check it is valid "
                        "and not expired).")


# ------------------------------------------------------------------ utils ---
def fix_negative_args(argv, flags=("--bbox",)):
    """argparse mistakes a value like -93.2,44.9,... for a flag on some Python
    versions. Rewrite '--bbox -93.2,...' as '--bbox=-93.2,...' so both forms work."""
    out, i = [], 0
    while i < len(argv):
        nxt = argv[i + 1] if i + 1 < len(argv) else ""
        if argv[i] in flags and len(nxt) > 1 and nxt[0] == "-" and (nxt[1].isdigit() or nxt[1] == "."):
            out.append(f"{argv[i]}={nxt}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def parse_bbox(text):
    try:
        w, s, e, n = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("bbox must be west,south,east,north")
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise argparse.ArgumentTypeError(
            "bbox must be west,south,east,north in lng/lat order "
            "(west < east, south < north); did you swap lat and lng?")
    return (w, s, e, n)


def haversine_m(lat1, lng1, lat2, lng2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lng2 - lng1) / 2) ** 2)
    return 2 * 6371008.8 * math.asin(math.sqrt(a))


def epoch_to_date(value):
    """Mapillary timestamps are usually epoch milliseconds."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if v > 1e11:
        v /= 1000.0
    return datetime.fromtimestamp(v, tz=timezone.utc).strftime("%Y-%m-%d")


def in_bbox(lat, lng, bbox):
    w, s, e, n = bbox
    return w <= lng <= e and s <= lat <= n


def read_meta(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def make_pbar(total, desc):
    return tqdm(total=total, desc=desc) if tqdm else None


# --------------------------------------------------------------- metadata ---
def tile_features(content, tile):
    from vt2geojson.tools import vt_bytes_to_geojson  # imported lazily
    return vt_bytes_to_geojson(content, tile.x, tile.y, tile.z,
                               layer=TILE_LAYER).get("features", [])


def feature_to_row(feature, tile):
    try:
        lng, lat = feature["geometry"]["coordinates"][:2]  # GeoJSON is [lng, lat]
        props = feature["properties"]
        image_id = str(props["id"])
        sequence_id = str(props.get("sequence_id", ""))
    except (KeyError, TypeError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return None
    if not (SAFE_ID.match(image_id) and SAFE_ID.match(sequence_id)):
        return None
    is_pano = bool(props.get("is_pano"))
    captured = props.get("captured_at", "")
    return {
        "image_id": image_id, "sequence_id": sequence_id,
        "lat": f"{lat:.7f}", "lng": f"{lng:.7f}",
        "captured_at": captured, "captured_date": epoch_to_date(captured),
        "compass_angle": props.get("compass_angle", ""),
        "is_pano": int(is_pano), "tile": f"{tile.z}/{tile.x}/{tile.y}",
    }


async def run_metadata(args, token):
    out = Path(args.out)
    meta_path, done_path = out / "metadata.csv", out / "tiles_done.txt"
    tiles = list(mercantile.tiles(*args.bbox, ZOOM))
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    todo = [t for t in tiles if f"{t.z}/{t.x}/{t.y}" not in done]
    seen = {r["image_id"] for r in read_meta(meta_path)} if meta_path.exists() else set()
    log.info("%d tiles in bbox, %d already done, %d to fetch", len(tiles), len(done), len(todo))

    new_file = not meta_path.exists()
    queue = asyncio.Queue()
    for t in todo:
        queue.put_nowait(t)
    stats = {"tiles_failed": 0, "images": 0}
    pbar = make_pbar(len(todo), "tiles")
    loop = asyncio.get_running_loop()

    with open(meta_path, "a", newline="") as mf, open(done_path, "a") as df:
        writer = csv.DictWriter(mf, fieldnames=META_FIELDS)
        if new_file:
            writer.writeheader()

        async def worker(session):
            while True:
                try:
                    tile = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                status, body = await http_get(session, TILE_URL.format(z=tile.z, x=tile.x, y=tile.y),
                                              params={"access_token": token})
                check_auth(status, body)
                rows = None
                if status == 200:
                    feats = await loop.run_in_executor(None, tile_features, body, tile)
                    # Store EVERY image in the tile (bbox and pano filters are applied at
                    # download time), so a tile is complete once it is marked done.
                    rows = [r for r in (feature_to_row(f, tile) for f in feats) if r]
                elif status in (204, 404):
                    rows = []  # no imagery in this tile
                if rows is None:
                    stats["tiles_failed"] += 1  # not marked done, so a rerun retries it
                else:
                    for r in rows:
                        if r["image_id"] not in seen:
                            seen.add(r["image_id"])
                            writer.writerow(r)
                            stats["images"] += 1
                    mf.flush()
                    df.write(f"{tile.z}/{tile.x}/{tile.y}\n")
                    df.flush()
                if pbar:
                    pbar.update(1)

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
            await asyncio.gather(*[worker(session) for _ in range(args.concurrency)])
    if pbar:
        pbar.close()
    log.info("Added %d images. Failed tiles: %d%s", stats["images"], stats["tiles_failed"],
             " (rerun to retry them)" if stats["tiles_failed"] else "")
    summarize(meta_path, args.bbox)


def summarize(meta_path, bbox):
    rows = read_meta(meta_path)
    inside = [r for r in rows if in_bbox(float(r["lat"]), float(r["lng"]), bbox)]
    dates = sorted(r["captured_date"] for r in inside if r["captured_date"])
    log.info("metadata.csv: %d images total (whole tiles are stored). Inside your bbox: "
             "%d images, %d panoramas, %d sequences, dates %s to %s",
             len(rows), len(inside), sum(r["is_pano"] == "1" for r in inside),
             len({r["sequence_id"] for r in inside}),
             dates[0] if dates else "?", dates[-1] if dates else "?")


# --------------------------------------------------------------- download ---
def thin_rows(rows, spacing_m):
    """Keep an image only if it is >= spacing_m from the last kept one in its sequence."""
    if spacing_m <= 0:
        return rows
    by_seq = {}
    for r in rows:
        by_seq.setdefault(r["sequence_id"], []).append(r)
    kept = []
    for seq_rows in by_seq.values():
        seq_rows.sort(key=lambda r: float(r["captured_at"] or 0))
        last = None
        for r in seq_rows:
            pt = (float(r["lat"]), float(r["lng"]))
            if last is None or haversine_m(*last, *pt) >= spacing_m:
                kept.append(r)
                last = pt
    return kept


def cap_per_cell(rows, cap, cell_m=25.0, seed=0):
    """Keep at most `cap` images per grid cell, drawing round-robin across the
    sequences in the cell so several sequences stay represented."""
    if cap <= 0 or not rows:
        return rows
    kx = 111320 * math.cos(math.radians(float(rows[0]["lat"])))
    ky = 110574
    cells = {}
    for r in rows:
        key = (int(float(r["lng"]) * kx // cell_m), int(float(r["lat"]) * ky // cell_m))
        cells.setdefault(key, {}).setdefault(r["sequence_id"], []).append(r)
    rng = random.Random(seed)
    kept = []
    for by_seq in cells.values():
        queues = list(by_seq.values())
        rng.shuffle(queues)
        for q in queues:
            rng.shuffle(q)
        picked = 0
        while picked < cap and queues:
            for q in queues:
                if picked >= cap:
                    break
                kept.append(q.pop())
                picked += 1
            queues = [q for q in queues if q]
    return kept


def select_rows(args, rows):
    if args.bbox:
        rows = [r for r in rows if in_bbox(float(r["lat"]), float(r["lng"]), args.bbox)]
    if not args.include_pano:
        rows = [r for r in rows if r["is_pano"] == "0"]
    if args.since:
        rows = [r for r in rows if r["captured_date"] and r["captured_date"] >= args.since]
    rows = thin_rows(rows, args.min_spacing_m)
    rows = cap_per_cell(rows, args.max_per_cell, args.cell_m, args.seed)
    if args.max_images and len(rows) > args.max_images:
        rows = random.Random(args.seed).sample(rows, args.max_images)
    return rows


def image_path(out, row):
    return out / "images" / f"{row['image_id']}.jpg"


async def download_one(session, token, out, row, info_file):
    path = image_path(out, row)
    if path.exists() and path.stat().st_size > 0:
        return "skipped"
    status, body = await http_get(session, GRAPH_URL.format(image_id=row["image_id"]),
                                  headers={"Authorization": f"OAuth {token}"},
                                  params={"fields": GRAPH_FIELDS})
    check_auth(status, body)
    if status != 200:
        return "failed"
    try:
        info = json.loads(body)
    except ValueError:
        return "failed"
    url = info.get(THUMB_FIELD)
    if not url:
        return "failed"
    status, img = await http_get(session, url)  # CDN link, no token needed
    if status != 200 or not img or not img.startswith(b"\xff\xd8"):  # JPEG magic bytes
        return "failed"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jpg.part")
    tmp.write_bytes(img)
    os.replace(tmp, path)  # atomic, so no half-written images
    info_file.write(json.dumps({
        "image_id": row["image_id"],
        "geometry": (info.get("geometry") or {}).get("coordinates"),
        "computed_geometry": (info.get("computed_geometry") or {}).get("coordinates"),
    }) + "\n")
    info_file.flush()
    return "ok"


async def run_download(args, token):
    out = Path(args.out)
    meta_path = out / "metadata.csv"
    if not meta_path.exists():
        sys.exit(f"{meta_path} not found. Run the metadata step first.")
    all_rows = read_meta(meta_path)
    rows = select_rows(args, all_rows)
    log.info("%d of %d images selected for download", len(rows), len(all_rows))

    queue = asyncio.Queue()
    for r in rows:
        queue.put_nowait(r)
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    pbar = make_pbar(len(rows), "images")
    with open(out / "downloaded.jsonl", "a") as info_file:

        async def worker(session):
            while True:
                try:
                    row = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                counts[await download_one(session, token, out, row, info_file)] += 1
                if pbar:
                    pbar.update(1)

        conn = aiohttp.TCPConnector(limit=args.concurrency * 2)
        async with aiohttp.ClientSession(connector=conn,
                                         timeout=aiohttp.ClientTimeout(total=60)) as session:
            await asyncio.gather(*[worker(session) for _ in range(args.concurrency)])
    if pbar:
        pbar.close()
    log.info("Downloaded %(ok)d, already had %(skipped)d, failed %(failed)d "
             "(rerun to retry failures)", counts)
    export_dataset(out, args.position, args.absolute_paths)


# ----------------------------------------------------------------- export ---
def _lnglat(value):
    try:
        return float(value[1]), float(value[0])  # -> (lat, lng)
    except (TypeError, ValueError, IndexError):
        return None


def export_dataset(out, position="computed", absolute=False):
    out = Path(out)
    info = {}
    info_path = out / "downloaded.jsonl"
    if info_path.exists():
        for line in info_path.read_text().splitlines():
            try:
                d = json.loads(line)
                info[d["image_id"]] = d
            except (ValueError, KeyError):
                continue

    written, fallbacks, bad = 0, 0, 0
    with open(out / "dataset.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DATASET_FIELDS)
        writer.writeheader()
        for r in read_meta(out / "metadata.csv"):
            path = image_path(out, r)
            if not path.exists():
                continue
            d = info.get(r["image_id"], {})
            orig, comp = _lnglat(d.get("geometry")), _lnglat(d.get("computed_geometry"))
            tile_pos = (float(r["lat"]), float(r["lng"]))
            if position == "computed" and comp:
                (lat, lng), src = comp, "computed"
            elif orig:
                (lat, lng), src = orig, ("original" if position == "original" else "original_fallback")
            else:
                (lat, lng), src = tile_pos, "tile"
            if src in ("original_fallback", "tile") and position == "computed":
                fallbacks += 1
            if not (-90 <= lat <= 90 and -180 <= lng <= 180):
                bad += 1
                continue
            writer.writerow({
                "image_path": str(path.resolve() if absolute else path.relative_to(out)),
                "lat": f"{lat:.7f}", "lng": f"{lng:.7f}",
                "image_id": r["image_id"], "sequence_id": r["sequence_id"],
                "captured_at": r["captured_at"], "compass_angle": r["compass_angle"],
                "pos_source": src,
                "orig_lat": f"{orig[0]:.7f}" if orig else "", "orig_lng": f"{orig[1]:.7f}" if orig else "",
                "comp_lat": f"{comp[0]:.7f}" if comp else "", "comp_lng": f"{comp[1]:.7f}" if comp else "",
                "source": "mapillary",
            })
            written += 1
    log.info("dataset.csv: %d rows (%d invalid skipped)", written, bad)
    if fallbacks:
        log.warning("%d rows lacked a computed position (see pos_source). Filter them out "
                    "if you want one consistent position type.", fallbacks)


# -------------------------------------------------------------------- cli ---
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out", default=DEFAULT_OUT, help=f"output folder (default {DEFAULT_OUT})")
        p.add_argument("--token-file", default=None,
                       help=f"file holding the token (default {DEFAULT_TOKEN_FILE}); "
                            "MAPILLARY_TOKEN overrides it")

    def export_opts(p):
        p.add_argument("--position", choices=["computed", "original"], default="computed",
                       help="which Mapillary position becomes lat/lng (default computed)")
        p.add_argument("--absolute-paths", action="store_true",
                       help="write absolute image paths (default: relative to --out)")

    m = sub.add_parser("metadata", help="fetch tile metadata only (no images)")
    common(m)
    m.add_argument("--bbox", type=parse_bbox, default=DEFAULT_BBOX,
                   help="west,south,east,north (default: Twin Cities metro)")
    m.add_argument("--concurrency", type=int, default=8)

    d = sub.add_parser("download", help="download thumbnails for metadata.csv rows")
    common(d)
    export_opts(d)
    d.add_argument("--bbox", type=parse_bbox, default=None,
                   help="only download images inside this west,south,east,north box")
    d.add_argument("--min-spacing-m", type=float, default=0.0,
                   help="thin each sequence to at least this many meters between images")
    d.add_argument("--include-pano", action="store_true", help="also download panoramas")
    d.add_argument("--since", default=None, help="only images captured on/after YYYY-MM-DD")
    d.add_argument("--max-per-cell", type=int, default=0,
                   help="keep at most this many images per grid cell, spread across "
                        "sequences (0 = no cap)")
    d.add_argument("--cell-m", type=float, default=25.0, help="grid cell size for --max-per-cell")
    d.add_argument("--max-images", type=int, default=0, help="random cap (0 = no cap)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--concurrency", type=int, default=16)

    e = sub.add_parser("export", help="rebuild dataset.csv from what is on disk")
    e.add_argument("--out", default=DEFAULT_OUT)
    export_opts(e)
    return ap


def main():
    args = build_parser().parse_args(fix_negative_args(sys.argv[1:]))
    setup_logging(Path(args.out))
    try:
        if args.cmd == "export":
            export_dataset(args.out, args.position, args.absolute_paths)
        elif args.cmd == "metadata":
            asyncio.run(run_metadata(args, load_token(args.token_file)))
        elif args.cmd == "download":
            asyncio.run(run_download(args, load_token(args.token_file)))
    except AuthError as exc:
        log.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        log.info("Interrupted. Progress is saved; rerun the same command to resume.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
