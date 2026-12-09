#!/usr/bin/env python3
"""Build the game's real data: docs/data/rounds.json plus docs/img/*.jpg.

Joins each run's predictions.csv to its splits.csv on the `row` column (so blank phone-photo ids do not
matter), keeps test images, picks photos spread over the campus, and writes 800 px EXIF-free JPEGs.

Example (from the repo root):
  python3 tools/build_site_data.py \
    --run-block runs/block100_all --run-random runs/random_all \
    --images /path/to/images /path/to/phone_images

Modes (change with --easy/--hard/--impossible, written as model/method):
  easy        GeoCLIP zero-shot            on the block pool
  hard        StreetCLIP pigeon_head_refine on the block pool
  impossible  StreetCLIP pigeon_head_refine on the random pool (its training set contains near-duplicates)
"""
import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

csv.field_size_limit(sys.maxsize)


def read_table(path):
    """Read a CSV or TSV (delimiter auto-detected) into a list of dicts."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        head = f.readline()
        f.seek(0)
        delim = "\t" if head.count("\t") > head.count(",") else ","
        return list(csv.DictReader(f, delimiter=delim))


def fnum(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def index_images(dirs):
    """basename -> full path, searching the given folders recursively."""
    idx = {}
    for d in dirs:
        for dp, _, files in os.walk(d):
            for fn in files:
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    idx.setdefault(fn, os.path.join(dp, fn))
    return idx


def find_image(row, idx):
    p = (row.get("image_path") or "").strip()
    if p and os.path.exists(p):
        return p
    base = os.path.basename(p.replace("\\", "/")) if p else ""
    if base and base in idx:
        return idx[base]
    iid = (row.get("image_id") or "").strip()
    if iid and iid + ".jpg" in idx:
        return idx[iid + ".jpg"]
    return None


def source_of(row):
    text = " ".join(str(row.get(k, "")) for k in ("source", "id", "image_id", "image_path", "device")).lower()
    return "own" if ("own" in text or (row.get("device") or "").strip()) else "mapillary"


def load_pool(run_dir, preds_wanted, eval_sets, idx, name):
    """Return {row: {...}} for rows that have every wanted model/method and an image on disk."""
    run = Path(run_dir)
    splits = {r["row"]: r for r in read_table(run / "splits.csv") if r.get("row") not in (None, "")}
    preds = defaultdict(dict)  # row -> {"model/method": (lat, lng)}
    truth = {}
    seen_sets = Counter()
    for r in read_table(run / "predictions.csv"):
        seen_sets[r.get("eval_set")] += 1
        if r.get("eval_set") not in eval_sets:
            continue
        key = f"{r['model']}/{r['method']}"
        if key not in preds_wanted:
            continue
        la, lo = fnum(r.get("pred_lat")), fnum(r.get("pred_lng"))
        tla, tlo = fnum(r.get("true_lat")), fnum(r.get("true_lng"))
        if None in (la, lo, tla, tlo):
            continue
        preds[r["row"]][key] = (la, lo)
        truth[r["row"]] = (tla, tlo)
    print(f"[{name}] prediction eval_set counts: {dict(seen_sets)}; using {sorted(eval_sets)}")

    out, missing_split, missing_img, partial = {}, 0, 0, 0
    for row, p in preds.items():
        if not all(k in p for k in preds_wanted):
            partial += 1
            continue
        s = splits.get(row)
        if s is None:
            missing_split += 1
            continue
        img = find_image(s, idx)
        if img is None:
            missing_img += 1
            continue
        t = truth[row]
        sla, slo = fnum(s.get("lat")), fnum(s.get("lng"))
        if sla is not None and (abs(sla - t[0]) > 1e-5 or abs(slo - t[1]) > 1e-5):
            print(f"  warning: row {row} truth differs between predictions and splits; using predictions")
        out[row] = {"row": row, "img_src": img, "truth": t, "pred": p, "source": source_of(s), "split": s.get("split", "")}
    print(f"[{name}] usable rows: {len(out)} (no image: {missing_img}, not in splits.csv: {missing_split}, missing a model: {partial})")
    return out


def spread(rows, n, cell_m, rng):
    """Pick up to n rows, at most one per cell first, so the pool covers the campus evenly."""
    rows = list(rows)
    rng.shuffle(rows)
    dlat = cell_m / 110574.0
    cells, rest, picked = set(), [], []
    for r in rows:
        la, lo = r["truth"]
        c = (int(la // dlat), int(lo // (cell_m / (111320.0 * math.cos(math.radians(la))))))
        if c in cells:
            rest.append(r)
        else:
            cells.add(c)
            picked.append(r)
    picked += rest
    return picked[:n]


def write_image(src, dst, max_size):
    im = Image.open(src)
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((max_size, max_size), Image.LANCZOS)
    im.save(dst, "JPEG", quality=85, optimize=True)  # no exif argument: metadata is dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-block", required=True, help="run folder with a block split (e.g. runs/block100_all)")
    ap.add_argument("--run-random", required=True, help="run folder with a random split (e.g. runs/random_all)")
    ap.add_argument("--images", nargs="+", required=True, help="folder(s) holding the images (searched recursively)")
    ap.add_argument("--out", default="docs", help="site folder (default docs)")
    ap.add_argument("--per-pool", type=int, default=500, help="photos per pool (2 pools, so 500 gives 1000 total)")
    ap.add_argument("--bbox", default=None, help="west,south,east,north: keep only Mapillary photos inside this box "
                    "(own photos are always kept). Write it as --bbox=-93.25,44.97,-93.22,44.98")
    ap.add_argument("--own-per-pool", type=int, default=50, help="how many of those are our own phone photos")
    ap.add_argument("--cell-m", type=float, default=25.0)
    ap.add_argument("--max-size", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-sets", default="test,test_unseen", help="which predictions.csv eval_set values count as held out")
    ap.add_argument("--easy", default="geoclip/geoclip_zs_global")
    ap.add_argument("--hard", default="streetclip/pigeon_head_refine")
    ap.add_argument("--impossible", default="streetclip/pigeon_head_refine")
    ap.add_argument("--dry-run", action="store_true", help="report counts only; write nothing")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    eval_sets = {s.strip() for s in a.eval_sets.split(",")}
    idx = index_images(a.images)
    print(f"indexed {len(idx)} image files")
    if not idx:
        sys.exit("No images found under --images. Check the path.")

    block = load_pool(a.run_block, {a.easy, a.hard}, eval_sets, idx, "block")
    rand = load_pool(a.run_random, {a.impossible}, eval_sets, idx, "random")
    if not block or not rand:
        sys.exit("A pool is empty. Check --eval-sets and the model/method names (see the counts above).")

    box = [float(x) for x in a.bbox.split(",")] if a.bbox else None
    if box and len(box) != 4:
        sys.exit("--bbox needs west,south,east,north")

    def in_box(r):
        return box is None or r["source"] == "own" or (box[0] <= r["truth"][1] <= box[2] and box[1] <= r["truth"][0] <= box[3])

    def choose(pool, name):
        pool = {k: r for k, r in pool.items() if in_box(r)}
        print(f"  [{name}] after --bbox: {len(pool)} rows ({sum(r['source'] == 'own' for r in pool.values())} own)")
        own = spread([r for r in pool.values() if r["source"] == "own"], a.own_per_pool, a.cell_m, rng)
        if len(own) < a.own_per_pool:
            print(f"  warning: only {len(own)} own photos available in the {name} pool (wanted {a.own_per_pool})")
        rest = spread([r for r in pool.values() if r["source"] != "own"], a.per_pool - len(own), a.cell_m, rng)
        out = own + rest
        rng.shuffle(out)
        return out

    chosen = {"block": choose(block, "block"), "random": choose(rand, "random")}
    for k, v in chosen.items():
        print(f"[{k}] picked {len(v)}; sources: {dict(Counter(r['source'] for r in v))}")
    if a.dry_run:
        return

    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for old in (out / "img").glob("*.jpg"):
        old.unlink()

    pools = {}
    for pool, key_for in (("block", None), ("random", None)):
        items = []
        for i, r in enumerate(chosen[pool]):
            name = f"{pool}_{i:04d}.jpg"  # position-based names: nothing about the original file leaks
            write_image(r["img_src"], out / "img" / name, a.max_size)
            pred = {}
            if pool == "block":
                pred = {"easy": list(r["pred"][a.easy]), "hard": list(r["pred"][a.hard])}
            else:
                pred = {"impossible": list(r["pred"][a.impossible])}
            items.append({"id": f"{pool}{i:04d}", "img": f"img/{name}",
                          "truth": [round(r["truth"][0], 7), round(r["truth"][1], 7)],
                          "source": r["source"], "pred": pred})
        pools[pool] = items

    lats = [r["truth"][0] for p in pools.values() for r in p]
    lngs = [r["truth"][1] for p in pools.values() for r in p]
    pad = 0.002
    bounds = [round(min(lngs) - pad, 5), round(min(lats) - pad, 5), round(max(lngs) + pad, 5), round(max(lats) + pad, 5)]

    data = {
        "version": 2,
        "bounds": bounds,
        "roundsPerGame": 5,
        "scoreScaleM": 300,
        "modes": {
            "easy": {"label": "Easy", "opponent": "GeoCLIP (zero-shot)",
                     "blurb": "A world-trained model that never saw this campus.", "pool": "block"},
            "hard": {"label": "Hard", "opponent": "Our model",
                     "blurb": "Trained with 100 m blocks of campus held out, so it has never seen the place in these photos.",
                     "pool": "block"},
            "impossible": {"label": "Impossible", "opponent": "Our model (memorized)",
                           "blurb": "Trained on near-duplicates of these photos, so it mostly remembers where they were taken.",
                           "pool": "random"},
        },
        "pools": pools,
    }
    (out / "data" / "rounds.json").write_text(json.dumps(data, separators=(",", ":")))
    size = sum(f.stat().st_size for f in (out / "img").glob("*.jpg")) / 1e6
    print(f"wrote {out/'data'/'rounds.json'} and {len(pools['block']) + len(pools['random'])} images ({size:.1f} MB)")
    print(f"map bounds from the data: {bounds}")


if __name__ == "__main__":
    main()
