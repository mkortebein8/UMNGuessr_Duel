#!/usr/bin/env python3
"""Write PLACEHOLDER data for the game: docs/data/rounds.json and docs/img/placeholder_*.jpg.

Run it from the repo root:  python3 tools/make_placeholder_data.py
The images are gradient cards with text, and the "model guesses" are random offsets from the truth.
Replace both with real data (build_site_data.py) before sharing the site.
"""
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
BOUNDS = [-93.255, 44.965, -93.215, 44.985]  # west, south, east, north
N = 12
rng = random.Random(7)


def offset(lat, lng, sigma_m):
    dy, dx = rng.gauss(0, sigma_m), rng.gauss(0, sigma_m)
    return [round(lat + dy / 110574, 7), round(lng + dx / (111320 * math.cos(math.radians(lat))), 7)]


def card(i, path):
    img = Image.new("RGB", (800, 600))
    px = img.load()
    base = [(40 + 17 * i) % 200 + 30, (90 + 23 * i) % 200 + 30, (150 + 31 * i) % 200 + 30]
    for y in range(600):
        for x in range(800):
            t = y / 600
            px[x, y] = (int(base[0] * (1 - t) + 20 * t), int(base[1] * (1 - t) + 30 * t), int(base[2] * (1 - t) + 60 * t))
    d = ImageDraw.Draw(img)
    big, small = ImageFont.load_default(size=64), ImageFont.load_default(size=28)
    d.text((400, 250), f"PLACEHOLDER {i + 1:02d}", fill="white", font=big, anchor="mm")
    d.text((400, 340), "replace with real game photos", fill="white", font=small, anchor="mm")
    img.save(path, "JPEG", quality=85)


def main():
    (DOCS / "img").mkdir(parents=True, exist_ok=True)
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    block, random_pool = [], []
    for i in range(N):
        lat = round(rng.uniform(BOUNDS[1] + 0.001, BOUNDS[3] - 0.001), 7)
        lng = round(rng.uniform(BOUNDS[0] + 0.001, BOUNDS[2] - 0.001), 7)
        name = f"placeholder_{i + 1:02d}.jpg"
        card(i, DOCS / "img" / name)
        easy = [round(lat + 4.3, 7), lng] if i == 3 else offset(lat, lng, 800)  # one guess far off the map
        base = {"id": f"ph{i + 1:02d}", "img": f"img/{name}", "truth": [lat, lng],
                "source": "own" if i % 2 else "mapillary"}
        block.append({**base, "pred": {"easy": easy, "hard": offset(lat, lng, 100)}})
        random_pool.append({**base, "pred": {"impossible": offset(lat, lng, 13)}})

    data = {
        "_note": "PLACEHOLDER DATA. Replace with the output of the real data script.",
        "version": 1,
        "bounds": BOUNDS,
        "roundsPerGame": 5,
        "scoreScaleM": 300,
        "modes": {
            "easy": {"label": "Easy", "opponent": "GeoCLIP (zero-shot)",
                     "blurb": "A world-trained model that never saw this campus. It usually lands about a kilometer off.",
                     "pool": "block"},
            "hard": {"label": "Hard", "opponent": "Our model",
                     "blurb": "Trained with 100 m blocks of campus held out, so it has never seen the place in these photos.",
                     "pool": "block"},
            "impossible": {"label": "Impossible", "opponent": "Our model (memorized)",
                           "blurb": "Trained on near-duplicates of these photos, so it mostly remembers where they were taken.",
                           "pool": "random"},
        },
        "pools": {"block": block, "random": random_pool},
    }
    (DOCS / "data" / "rounds.json").write_text(json.dumps(data, indent=1))
    print(f"Wrote {N} placeholder rounds to {DOCS / 'data' / 'rounds.json'}")


if __name__ == "__main__":
    main()
