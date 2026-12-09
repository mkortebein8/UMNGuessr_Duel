#!/usr/bin/env python3
"""Turn phone photos (iPhone HEIC/JPEG, Pixel JPEG) into dataset_own.csv.

Reads the GPS position, heading and capture time from each photo's EXIF, writes a
resized, EXIF-free JPEG copy into <out>/images/, and produces a CSV with the same
columns as the Mapillary dataset.csv (plus device and h_error_m), so
split_dataset.py and your training script work on either source.

Photos with no usable GPS, bad coordinates, or a position outside --bbox are not
dropped silently: they go to rejected.csv with a reason.

Example:
  python photos_to_dataset.py --photos ~/Photos/umn_walk --out data/own \
      --bbox -93.255,44.965,-93.215,44.985 --absolute-paths \
      --merge-with data/mapillary_test/dataset.csv
"""
import argparse
import csv
import hashlib
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image, ImageOps

try:  # iPhone photos are HEIC by default
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_OK = True
except ImportError:
    HEIF_OK = False

EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
FIELDS = ["image_path", "lat", "lng", "image_id", "sequence_id", "captured_at",
          "compass_angle", "pos_source", "orig_lat", "orig_lng", "comp_lat", "comp_lng",
          "source", "device", "h_error_m"]
GPS_IFD, EXIF_IFD = 0x8825, 0x8769


def fix_negative_args(argv, flags=("--bbox",)):
    """Let '--bbox -93.2,...' work on Python versions whose argparse rejects it."""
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
        raise argparse.ArgumentTypeError("bbox must be west,south,east,north in lng/lat order")
    return w, s, e, n


def _deg(value, ref):
    d, m, s = (float(x) for x in value)
    deg = d + m / 60 + s / 3600
    return -deg if str(ref).upper().startswith(("S", "W")) else deg


def read_photo(path, tz):
    """Return (PIL image, info dict). info has lat/lng/heading/time/device/h_error or None."""
    img = Image.open(path)
    exif = img.getexif()
    gps = exif.get_ifd(GPS_IFD)
    sub = exif.get_ifd(EXIF_IFD)
    info = {"lat": None, "lng": None, "heading": "", "captured_ms": None,
            "device": "", "h_error": ""}
    try:
        if gps and 2 in gps and 4 in gps:
            info["lat"] = _deg(gps[2], gps.get(1, "N"))
            info["lng"] = _deg(gps[4], gps.get(3, "E"))
        if 17 in gps:
            info["heading"] = f"{float(gps[17]) % 360:.1f}"
        if 31 in gps:  # horizontal positioning error in meters (iPhone writes this)
            info["h_error"] = f"{float(gps[31]):.1f}"
    except (TypeError, ValueError, ZeroDivisionError):
        info["lat"] = info["lng"] = None
    raw_dt = sub.get(36867) or exif.get(0x0132)
    if raw_dt:
        try:
            dt = datetime.strptime(str(raw_dt).strip(), "%Y:%m:%d %H:%M:%S")
            off = str(sub.get(36881, "")).strip()  # OffsetTimeOriginal like -06:00
            if len(off) == 6 and off[0] in "+-" and off[3] == ":":
                delta = timedelta(hours=int(off[1:3]), minutes=int(off[4:6]))
                dt = dt.replace(tzinfo=timezone(delta if off[0] == "+" else -delta))
            else:
                dt = dt.replace(tzinfo=tz)
            info["captured_ms"] = int(dt.timestamp() * 1000)
        except ValueError:
            pass
    make, model = str(exif.get(0x010F, "")).strip(), str(exif.get(0x0110, "")).strip()
    info["device"] = f"{make} {model}".strip()
    return img, info


def source_label(device):
    d = device.lower()
    if "apple" in d or "iphone" in d:
        return "own_iphone"
    if "google" in d or "pixel" in d:
        return "own_pixel"
    return "own_other"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", required=True, nargs="+", help="folder(s) of photos (searched recursively)")
    ap.add_argument("--out", default="data/own")
    ap.add_argument("--bbox", type=parse_bbox, default=None,
                    help="reject photos whose GPS is outside west,south,east,north")
    ap.add_argument("--max-size", type=int, default=1024, help="longest edge in px (default 1024)")
    ap.add_argument("--max-h-error-m", type=float, default=0.0,
                    help="reject photos with a reported GPS error above this (0 = off)")
    ap.add_argument("--session-gap-min", type=float, default=10.0,
                    help="a gap longer than this starts a new sequence_id")
    ap.add_argument("--tz", default="America/Chicago", help="timezone if the photo has no offset")
    ap.add_argument("--absolute-paths", action="store_true")
    ap.add_argument("--merge-with", default=None,
                    help="existing dataset.csv (e.g. Mapillary) to combine into dataset_all.csv")
    args = ap.parse_args(fix_negative_args(sys.argv[1:]))

    tz = ZoneInfo(args.tz)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    files = sorted(p for root in args.photos for p in Path(root).expanduser().rglob("*")
                   if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith("."))
    if not files:
        sys.exit("No photos found.")
    if any(p.suffix.lower() in (".heic", ".heif") for p in files) and not HEIF_OK:
        sys.exit("Found HEIC photos but pillow-heif is not installed. "
                 "Run: uv add pillow-heif   (or export the photos as JPEG).")

    rows, rejected, seen_hash = [], [], set()
    for p in files:
        digest = hashlib.sha1(p.read_bytes()).hexdigest()[:12]
        if digest in seen_hash:
            rejected.append((p, "duplicate_file"))
            continue
        seen_hash.add(digest)
        try:
            img, info = read_photo(p, tz)
            img.load()
        except Exception as exc:  # unreadable or corrupt file
            rejected.append((p, f"unreadable:{type(exc).__name__}"))
            continue
        lat, lng = info["lat"], info["lng"]
        if lat is None or lng is None:
            rejected.append((p, "no_gps"))
            continue
        if not (-90 <= lat <= 90 and -180 <= lng <= 180) or (lat == 0 and lng == 0):
            rejected.append((p, "bad_coordinates"))
            continue
        if args.bbox and not (args.bbox[0] <= lng <= args.bbox[2] and args.bbox[1] <= lat <= args.bbox[3]):
            rejected.append((p, "outside_bbox"))
            continue
        if args.max_h_error_m and info["h_error"] and float(info["h_error"]) > args.max_h_error_m:
            rejected.append((p, f"gps_error_{info['h_error']}m"))
            continue

        image_id = f"own_{digest}"
        dest = out / "images" / f"{image_id}.jpg"
        if not dest.exists():
            clean = ImageOps.exif_transpose(img).convert("RGB")  # applies phone rotation
            clean.thumbnail((args.max_size, args.max_size), Image.LANCZOS)
            clean.save(dest, "JPEG", quality=90)  # saved without EXIF, so no GPS leaks
        rows.append({
            "image_path": str(dest.resolve() if args.absolute_paths else dest.relative_to(out)),
            "lat": f"{lat:.7f}", "lng": f"{lng:.7f}", "image_id": image_id,
            "sequence_id": "", "captured_at": info["captured_ms"] if info["captured_ms"] else "",
            "compass_angle": info["heading"], "pos_source": "phone_exif",
            "orig_lat": f"{lat:.7f}", "orig_lng": f"{lng:.7f}", "comp_lat": "", "comp_lng": "",
            "source": source_label(info["device"]), "device": info["device"],
            "h_error_m": info["h_error"],
        })

    # sequence ids: one per capture session (new session after a long gap)
    rows.sort(key=lambda r: (r["captured_at"] == "", r["captured_at"] or 0, r["image_id"]))
    per_day, last_t, current = Counter(), None, None
    for r in rows:
        if r["captured_at"] == "":
            r["sequence_id"] = "own_notime"
            continue
        t = r["captured_at"]
        day = datetime.fromtimestamp(t / 1000, tz).strftime("%Y%m%d")
        if last_t is None or (t - last_t) > args.session_gap_min * 60_000 or current is None \
                or not current.startswith(f"own_{day}"):
            per_day[day] += 1
            current = f"own_{day}_{per_day[day]}"
        r["sequence_id"] = current
        last_t = t

    with open(out / "dataset_own.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(out / "rejected.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "reason"])
        for p, reason in rejected:
            w.writerow([str(p), reason])

    print(f"{len(files)} photos found -> {len(rows)} usable, {len(rejected)} rejected "
          f"({dict(Counter(r for _, r in rejected))})")
    print("By device:", dict(Counter(r["source"] for r in rows)))
    seqs = Counter(r["sequence_id"] for r in rows)
    print(f"Sequences (capture sessions): {len(seqs)}; images per session: {dict(seqs)}")
    errs = [float(r["h_error_m"]) for r in rows if r["h_error_m"]]
    if errs:
        errs.sort()
        print(f"GPS error reported for {len(errs)} photos: median {statistics.median(errs):.1f} m, "
              f"90th percentile {errs[max(0, math.ceil(0.9 * len(errs)) - 1)]:.1f} m, max {errs[-1]:.1f} m")
    else:
        print("No GPS error values in the EXIF (normal for Pixel photos). Treat positions as roughly 5-15 m.")
    print(f"Wrote {out / 'dataset_own.csv'} and {out / 'rejected.csv'}")

    if args.merge_with:
        with open(args.merge_with, newline="") as f:
            reader = csv.DictReader(f)
            other = list(reader)
            fields = list(reader.fieldnames)
        fields += [c for c in FIELDS if c not in fields]
        with open(out / "dataset_all.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(other)
            w.writerows(rows)
        print(f"Wrote {out / 'dataset_all.csv'}: {len(other)} + {len(rows)} rows")


if __name__ == "__main__":
    main()
