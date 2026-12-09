#!/usr/bin/env python3
"""Coverage report for metadata.csv produced by mapillary_collect.py.

Streams the CSV (low memory) and reports, for images inside a bounding box:
  - totals, panoramas, sequences, images per sequence
  - images per year and per month (season mix), and compass-heading mix
  - how many images survive thinning at 3 m and 5 m spacing
  - grid-cell coverage, and how many cells are crossed by 2+ sequences
    (needed if you want to split train/test by sequence without losing places)
Writes coverage_cells.csv and, if matplotlib is installed, coverage_map.png.

Example:
  python coverage_report.py --meta data/mapillary/metadata.csv \
      --bbox -93.255,44.965,-93.215,44.985 --out data/coverage
"""
import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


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
    w, s, e, n = (float(v) for v in text.split(","))
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise argparse.ArgumentTypeError("bbox must be west,south,east,north (lng/lat order)")
    return w, s, e, n


def thinned_count(points, spacing_m, lat0):
    """points: list of (t, lat, lng) for ONE sequence."""
    kx, ky = 111320 * math.cos(math.radians(lat0)), 110574
    kept, last = 0, None
    for _, lat, lng in sorted(points):
        if last is None or math.hypot((lng - last[1]) * kx, (lat - last[0]) * ky) >= spacing_m:
            kept += 1
            last = (lat, lng)
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="path to metadata.csv")
    ap.add_argument("--bbox", type=parse_bbox, required=True, help="west,south,east,north")
    ap.add_argument("--cell-m", type=float, default=25.0, help="grid cell size in meters")
    ap.add_argument("--include-pano", action="store_true")
    ap.add_argument("--out", default="data/coverage")
    args = ap.parse_args(fix_negative_args(sys.argv[1:]))

    w, s, e, n = args.bbox
    lat0 = (s + n) / 2
    kx, ky = 111320 * math.cos(math.radians(lat0)), 110574
    nx = max(1, math.ceil((e - w) * kx / args.cell_m))
    ny = max(1, math.ceil((n - s) * ky / args.cell_m))

    cell_count = Counter()
    cell_seqs = defaultdict(set)
    seq_points = defaultdict(list)
    years, months, compass = Counter(), Counter(), Counter()
    total = inside = panos = 0

    with open(args.meta, newline="") as f:
        for r in csv.DictReader(f):
            total += 1
            lat, lng = float(r["lat"]), float(r["lng"])
            if not (w <= lng <= e and s <= lat <= n):
                continue
            inside += 1
            if r["is_pano"] == "1":
                panos += 1
                if not args.include_pano:
                    continue
            ix = min(nx - 1, int((lng - w) * kx // args.cell_m))
            iy = min(ny - 1, int((lat - s) * ky // args.cell_m))
            cell_count[(ix, iy)] += 1
            cell_seqs[(ix, iy)].add(r["sequence_id"])
            try:
                t = float(r["captured_at"])
            except ValueError:
                t = 0.0
            seq_points[r["sequence_id"]].append((t, lat, lng))
            if r["captured_date"]:
                years[r["captured_date"][:4]] += 1
                months[r["captured_date"][5:7]] += 1
            try:
                compass[int(float(r["compass_angle"]) % 360 // 45)] += 1
            except ValueError:
                pass

    used = sum(cell_count.values())
    if not used:
        raise SystemExit("No images inside that bbox. Check the bbox and the CSV.")
    per_seq = sorted(len(v) for v in seq_points.values())
    multi = sum(1 for c in cell_seqs.values() if len(c) >= 2)

    print(f"CSV rows: {total:,}; inside bbox: {inside:,}; panoramas inside: {panos:,}")
    print(f"Images analysed (panoramas {'included' if args.include_pano else 'excluded'}): {used:,}")
    print(f"Sequences: {len(per_seq):,}; images per sequence: median {per_seq[len(per_seq)//2]:,}, "
          f"max {per_seq[-1]:,}")
    for sp in (3, 5):
        kept = sum(thinned_count(p, sp, lat0) for p in seq_points.values())
        print(f"After thinning to >= {sp} m spacing: {kept:,} images")
    print(f"Grid: {nx} x {ny} cells of {args.cell_m:g} m; occupied cells: {len(cell_count):,}; "
          f"cells crossed by 2+ sequences: {multi:,} ({multi / len(cell_count):.0%} of occupied)")
    print("Images per year:", dict(sorted(years.items())))
    print("Images per month:", dict(sorted(months.items())))
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    print("Heading (compass_angle, 45-degree bins starting at N):",
          {names[k]: compass[k] for k in range(8)})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "coverage_cells.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["cell_lat", "cell_lng", "n_images", "n_sequences"])
        for (ix, iy), c in sorted(cell_count.items()):
            wr.writerow([f"{s + (iy + 0.5) * args.cell_m / ky:.6f}",
                         f"{w + (ix + 0.5) * args.cell_m / kx:.6f}", c, len(cell_seqs[(ix, iy)])])
    print(f"Wrote {out / 'coverage_cells.csv'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.colors import LogNorm
    except ImportError:
        print("matplotlib not installed: skipped the map (pip install matplotlib).")
        return
    counts = np.zeros((ny, nx))
    seqs = np.zeros((ny, nx))
    for (ix, iy), c in cell_count.items():
        counts[iy, ix] = c
        seqs[iy, ix] = len(cell_seqs[(ix, iy)])
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    extent = (w, e, s, n)
    aspect = 1 / math.cos(math.radians(lat0))
    im = axes[0].imshow(np.ma.masked_equal(counts, 0), origin="lower", extent=extent,
                        aspect=aspect, cmap="viridis", norm=LogNorm(vmin=1))
    axes[0].set_title(f"Images per {args.cell_m:g} m cell (white = none)")
    fig.colorbar(im, ax=axes[0], shrink=0.7)
    im2 = axes[1].imshow(np.ma.masked_equal(np.minimum(seqs, 5), 0), origin="lower", extent=extent,
                         aspect=aspect, cmap="plasma", vmin=1, vmax=5)
    axes[1].set_title("Distinct sequences per cell (5 = 5 or more)")
    fig.colorbar(im2, ax=axes[1], shrink=0.7)
    for ax in axes:
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
    fig.savefig(out / "coverage_map.png", dpi=150)
    print(f"Wrote {out / 'coverage_map.png'}")


if __name__ == "__main__":
    main()
