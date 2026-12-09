"""
train_eval.py  --  Step 2 of 2: spatial splits, geocells, PIGEON heads, baselines, metrics.

PIPELINE (each step is one section below, in this order)
    1. Load    metadata.csv + <model>.npy written by embed_images.py.
    2. Split   --split-mode random (default): each image goes to train / val / test at random,
               so test images sit near training images, as in PIGEON. With dense Mapillary
               sequences, the frame next to a test image is often in train; --buffer-m drops
               training images that close to a val/test image.
               --split-mode block: cut the map into --block-m squares and send WHOLE squares to
               one split. That tests places the model has never seen.
    3. Cells   k-means on the TRAIN coordinates (in meters, --crs) -> geocell centers.
               Roughly --images-per-cell training images per cell.
    4. Train   For each model: a PIGEON head = one linear layer embedding -> geocell scores,
               trained with PIGEON's haversine-smoothed loss. After every epoch it is scored
               on val; it stops after --patience epochs without improvement and keeps the best
               epoch's weights (--patience 0: run all --max-epochs, keep the last epoch).
    5. Eval    On the test split (and --extra-test, e.g. your phone photos), these methods:
                 pigeon_head         top-scoring cell -> that cell's center (PIGEON, no refinement)
                 pigeon_head_refine  among training images in the top --refine-topk cells, take
                                     the most similar one's location (a simplified stand-in for
                                     PIGEON's ProtoRefiner, not a reimplementation of it)
                 knn                 most similar training image anywhere (no training)
                 geoclip_zs_global   GeoCLIP alone with its 100K worldwide gallery (no training)
                 geoclip_zs_aoi      GeoCLIP alone with a grid over your area (no training)
                 train_center        always guess the middle of the training data (floor)
    6. Save    results.csv, predictions.csv (one row per image x model x method, ready to map),
               geocells.csv, splits.csv, history_<model>.csv, heads/<model>.pt, run_config.json

WHAT "PIGEON HEAD" MEANS HERE
    In embed mode with base_model=None, panorama=False, multi_task=False, heading=False,
    PIGEON's SuperGuessr (models/super_guessr.py) reduces to:
        logits  = cell_layer(embedding)                      nn.Linear(embed_dim, num_cells)
        targets = exp(-(d - d_min) / tau)                    preprocessing/utils.py smooth_labels
                  d = haversine km from the true location to every cell center
        loss    = nn.CrossEntropyLoss()(logits, targets)     soft-target cross-entropy
        guess   = center of argmax(logits)
    That is all this script reimplements (PigeonHead, smoothed_targets, train_head), so it doesn't
    need PIGEON's 2022 environment. Its loss and guesses were checked against PIGEON's own
    SuperGuessr code on the same inputs.
    Note: the targets are NOT normalized to sum to 1. The nearest cell gets 1, others get less.
    That's PIGEON's behavior and is kept as is.

Example:
    python train_eval.py --data emb/streetview --out runs/v1 --extra-test emb/phone
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyproj import Transformer
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

EARTH_RADIUS_M = 6378137.0  # same constant PIGEON uses (preprocessing/geo_utils.py)


# ----------------------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------------------

def haversine_km_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Great-circle distance from every point in a to every point in b.
    a: (N, 2), b: (M, 2), both (lng, lat) in degrees -> (N, M) in km.
    Same formula as PIGEON's haversine_matrix, except b is (M, 2) instead of transposed (2, M)."""
    a, b = torch.deg2rad(a), torch.deg2rad(b)
    dlng = a[:, None, 0] - b[None, :, 0]
    dlat = a[:, None, 1] - b[None, :, 1]
    h = torch.sin(dlat / 2) ** 2 + \
        torch.cos(a[:, None, 1]) * torch.cos(b[None, :, 1]) * torch.sin(dlng / 2) ** 2
    return 2 * EARTH_RADIUS_M * torch.arcsin(torch.sqrt(h.clamp(max=1.0))) / 1000


def haversine_km(lng1, lat1, lng2, lat2) -> np.ndarray:
    """Row-by-row great-circle distance in km (numpy): point i in set 1 vs point i in set 2."""
    lng1, lat1, lng2, lat2 = map(np.radians, (lng1, lat1, lng2, lat2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0, 1))) / 1000


class Projector:
    """lng/lat (EPSG:4326) <-> a projected CRS in meters. k-means and grid blocks need
    meters: in degrees, one unit of longitude is shorter than one unit of latitude at 45 N."""

    def __init__(self, crs: str):
        self.fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        self.inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def to_xy(self, lng, lat) -> np.ndarray:
        x, y = self.fwd.transform(np.asarray(lng), np.asarray(lat))
        return np.column_stack([x, y])

    def to_lnglat(self, xy: np.ndarray) -> np.ndarray:
        lng, lat = self.inv.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([lng, lat])


# ----------------------------------------------------------------------------------------
# 1. Load what embed_images.py wrote
# ----------------------------------------------------------------------------------------

def load_embedding_dir(d: Path, models: list[str] | None):
    meta = pd.read_csv(d / "metadata.csv")
    available = sorted(p.stem for p in d.glob("*.npy"))
    models = models or available
    feats = {}
    for m in models:
        if m not in available:
            sys.exit(f"{d} has no {m}.npy (it has: {available}).")
        X = np.load(d / f"{m}.npy").astype(np.float32)
        if len(X) != len(meta):
            sys.exit(f"{d / (m + '.npy')} has {len(X)} rows but metadata.csv has {len(meta)}.")
        feats[m] = X
    zs_path = d / "geoclip_zeroshot.csv"
    zs = pd.read_csv(zs_path) if zs_path.exists() else None
    return meta, feats, zs


# ----------------------------------------------------------------------------------------
# 2. Spatial split
# ----------------------------------------------------------------------------------------

def make_split(xy: np.ndarray, mode: str, block_m: float, val_frac: float, test_frac: float,
               seed: int, buffer_m: float):
    """Assign groups of images to test, then val, then train.

    mode="random": every image is its own group, so this is a plain random split.
    mode="block":  a group is one --block-m x --block-m grid square, so whole squares move
                   together and test areas are unseen in training.

    Groups are visited in random order. Test takes groups until it holds >= test_frac of the
    images, then val until >= val_frac, and everything left is train. In block mode the
    fractions come out approximate because whole squares move together.

    buffer_m > 0 also removes ("buffer") training images within buffer_m of any val/test image,
    so a test image's near-identical neighboring frames can't be in train. Buffered images
    aren't used anywhere. (In block mode it only matters at square edges.)"""
    if mode == "random":
        block_id = np.arange(len(xy))
    else:
        bx = np.floor(xy[:, 0] / block_m).astype(np.int64)
        by = np.floor(xy[:, 1] / block_m).astype(np.int64)
        block_id = pd.factorize(pd.Series(list(zip(bx, by))))[0]
    n_blocks = block_id.max() + 1
    counts = np.bincount(block_id, minlength=n_blocks)

    rng = np.random.default_rng(seed)
    block_split = np.full(n_blocks, "train", dtype=object)
    n_test = n_val = 0
    for b in rng.permutation(n_blocks):
        if n_test < test_frac * len(xy):
            block_split[b] = "test"
            n_test += counts[b]
        elif n_val < val_frac * len(xy):
            block_split[b] = "val"
            n_val += counts[b]
        else:
            break
    split = block_split[block_id].astype("U10")  # wide enough for "buffer"

    if buffer_m > 0:
        held = split != "train"
        nn_held = NearestNeighbors(n_neighbors=1).fit(xy[held])
        dist, _ = nn_held.kneighbors(xy[~held])
        train_idx = np.where(~held)[0]
        split[train_idx[dist[:, 0] < buffer_m]] = "buffer"

    return split, block_id, n_blocks


def split_main(meta: pd.DataFrame, xy: np.ndarray, args):
    """Run make_split with the command-line settings, store the result in meta, report it,
    and return boolean masks (train, val, test)."""
    split, block_id, n_blocks = make_split(xy, args.split_mode, args.block_m, args.val_frac,
                                           args.test_frac, args.split_seed, args.buffer_m)
    meta["split"], meta["block_id"] = split, block_id
    counts = meta["split"].value_counts()
    how = "random" if args.split_mode == "random" else f"{n_blocks} blocks of {args.block_m:g} m"
    print(f"Split: {how}. Images per split: {counts.to_dict()}")
    for s in ["train", "val", "test"]:
        if counts.get(s, 0) == 0:
            sys.exit(f"The '{s}' split is empty: use a smaller --block-m, a smaller "
                     "--buffer-m, or more images.")
    return tuple(meta["split"] == s for s in ["train", "val", "test"])


# ----------------------------------------------------------------------------------------
# 3. Geocells
# ----------------------------------------------------------------------------------------

def make_geocells(train_xy: np.ndarray, images_per_cell: int, min_cells: int, seed: int,
                  center: str) -> np.ndarray:
    """k-means on training coordinates (meters). Returns cell centers, shape (K, 2), in meters.

    center="centroid": the k-means mean. On a curved corridor it can land off the street.
    center="medoid":   the training image closest to that mean, so every guess is a real
                       place where you have imagery."""
    k = max(min_cells, int(round(len(train_xy) / images_per_cell)))
    k = min(k, len(train_xy))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(train_xy)
    centers = km.cluster_centers_
    if center == "medoid":
        for c in range(k):
            members = np.where(km.labels_ == c)[0]
            d = np.linalg.norm(train_xy[members] - centers[c], axis=1)
            centers[c] = train_xy[members[d.argmin()]]
    return centers


def nearest_cell(xy: np.ndarray, centers_xy: np.ndarray) -> np.ndarray:
    """Index of the closest cell center for each point: the point's "true" geocell.
    (With smoothed targets this is exactly the cell that gets target 1.)"""
    return NearestNeighbors(n_neighbors=1).fit(centers_xy).kneighbors(xy)[1][:, 0]


def auto_tau_km(centers_lnglat: np.ndarray) -> float:
    """Median distance from each cell center to its nearest neighboring center, in km.
    With this tau, a cell one 'cell-spacing' away gets target exp(-1) ~ 0.37."""
    c = torch.tensor(centers_lnglat, dtype=torch.float64)
    d = haversine_km_matrix(c, c)
    d.fill_diagonal_(float("inf"))
    return float(d.min(dim=1).values.median())


# ----------------------------------------------------------------------------------------
# 4. Features and the PIGEON head
# ----------------------------------------------------------------------------------------

class FeatureNorm:
    """How embeddings are scaled before the head. Fit on train only, apply to everything.
      standardize: per-dimension z-score using train mean/std (default). CLIP embeddings share a
                   large common component (every vector points roughly the same way) and the
                   location information sits in small differences. Subtracting the mean removes
                   the common part, and dividing by the std puts all dims on one scale. Trains
                   fastest and most reliably in testing.
      l2:          each vector scaled to length 1. Leaves the common component in, so the head
                   learns slowly: needs a larger --lr (about 1e-2).
      none:        raw (what PIGEON does with its 1024-d embeddings)."""

    def __init__(self, mode: str):
        self.mode = mode
        self.mean = self.std = None

    def fit(self, X: np.ndarray) -> "FeatureNorm":
        if self.mode == "standardize":
            self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        if self.mode == "l2":
            return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
        if self.mode == "standardize":
            return (X - self.mean) / self.std
        return X


class PigeonHead(nn.Module):
    """PIGEON's SuperGuessr with base_model=None, panorama=False, multi_task=False,
    heading=False: a single linear layer. Named cell_layer like PIGEON's so the weights
    line up with SuperGuessr's state_dict."""

    def __init__(self, embed_dim: int, num_cells: int):
        super().__init__()
        self.cell_layer = nn.Linear(embed_dim, num_cells)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cell_layer(x)  # logits, one score per geocell


def smoothed_targets(dist_km: torch.Tensor, tau_km: float) -> torch.Tensor:
    """PIGEON's haversine label smoothing (preprocessing/utils.py smooth_labels).
    dist_km: (N, K) distance from each image's true location to each cell center.
    The nearest cell gets 1, a cell x km farther away gets exp(-x / tau)."""
    adj = dist_km - dist_km.min(dim=-1, keepdim=True).values
    return torch.exp(-adj / tau_km)


def train_head(X_tr, T_tr, X_va, T_va, va_lnglat, centers_lnglat, args, device):
    """Mini-batch AdamW on the soft-target loss, keeping the epoch with the best val score.

    X_*: (n, dim) features. T_*: (n, K) smoothed targets. va_lnglat: true val locations.
    Returns the head with the best weights loaded, and a per-epoch history table."""
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    X_tr, T_tr = torch.tensor(X_tr, device=device), T_tr.to(device)
    X_va, T_va = torch.tensor(X_va, device=device), T_va.to(device)
    centers = torch.tensor(centers_lnglat, dtype=torch.float32)

    head = PigeonHead(X_tr.shape[1], T_tr.shape[1]).to(device)
    # PIGEON uses AdamW too (training/train_eval_loop.py). Its lr (2e-5) is meant for
    # millions of images; a linear head on ~10k needs a larger one (default 3e-4).
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score, best_state, best_epoch, wait = float("inf"), None, -1, 0
    history = []
    for epoch in range(args.max_epochs):
        # --- one pass over the training set in shuffled mini-batches ---
        head.train()
        perm = torch.randperm(len(X_tr), generator=gen).to(device)
        total = 0.0
        for i in range(0, len(X_tr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = F.cross_entropy(head(X_tr[idx]), T_tr[idx])  # = PIGEON's loss_clf
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        # --- score on val ---
        head.eval()
        with torch.no_grad():
            logits = head(X_va)
            val_loss = F.cross_entropy(logits, T_va).item()
            guess = centers[logits.argmax(dim=1).cpu()].numpy()
        val_err = haversine_km(va_lnglat[:, 0], va_lnglat[:, 1], guess[:, 0], guess[:, 1])
        row = {"epoch": epoch, "train_loss": total / len(X_tr), "val_loss": val_loss,
               "val_median_km": float(np.median(val_err))}
        history.append(row)

        # --- early stopping ---
        # "loss" is smoother; "median_km" is the number you report but jumpier on a small val set.
        score = row["val_loss"] if args.select_on == "loss" else row["val_median_km"]
        if score < best_score - 1e-6:
            best_score, best_state, best_epoch, wait = score, copy.deepcopy(head.state_dict()), epoch, 0
        else:
            wait += 1
            if args.patience > 0 and wait >= args.patience:
                break

    if args.patience <= 0:  # early stopping off: keep the weights from the last epoch
        best_state, best_epoch = copy.deepcopy(head.state_dict()), epoch

    # Sanity warnings. Early in training the head mostly learns which cells are common in the
    # TRAIN split. Because the split is spatial, that can make val loss go UP for a while before
    # the image features start to help, hence the generous default patience.
    if args.patience > 0 and best_epoch == 0:
        print("    WARNING: best epoch was 0, the head never improved on val. Try a larger "
              "--patience or --lr, or --feature-norm standardize.")
    elif args.patience > 0 and best_epoch >= args.max_epochs - args.patience:
        print("    WARNING: still improving when training stopped. Raise --max-epochs or --lr.")

    head.load_state_dict(best_state)
    head.eval()
    kept = "kept last epoch" if args.patience <= 0 else f"best epoch {best_epoch}"
    print(f"    stopped after epoch {epoch}; {kept} "
          f"(val loss {history[best_epoch]['val_loss']:.4f}, "
          f"val median {history[best_epoch]['val_median_km']:.2f} km)")
    return head, pd.DataFrame(history)


# ----------------------------------------------------------------------------------------
# 5. Prediction methods. Each returns guesses as (n, 2) (lng, lat).
# ----------------------------------------------------------------------------------------

@torch.no_grad()
def predict_head(head, X, centers_lnglat, topk, device):
    logits = head(torch.tensor(X, device=device)).cpu()
    top = logits.topk(min(topk, logits.shape[1]), dim=1).indices  # (n, topk) cell ids, best first
    return centers_lnglat[top[:, 0].numpy()], top.numpy()


def unit(X: np.ndarray) -> torch.Tensor:
    """L2-normalize rows, so a dot product is cosine similarity."""
    return F.normalize(torch.tensor(X, dtype=torch.float32), dim=1)


def predict_knn(X_query, X_train, train_lnglat):
    """Location of the single most similar training image (cosine similarity of raw embeddings)."""
    sims = unit(X_query) @ unit(X_train).T  # (n_query, n_train)
    return train_lnglat[sims.argmax(dim=1).numpy()]


def predict_refine(X_query, top_cells, X_train, train_cell, train_lnglat):
    """Simplified refinement: like knn, but only training images whose cell is in the head's
    top-k cells are allowed. The head narrows the area, visual similarity picks the spot.
    (PIGEON's ProtoRefiner compares against cluster prototypes inside the candidate cells and
    weighs in the head's probabilities. This keeps only the core idea.)"""
    sims = unit(X_query) @ unit(X_train).T  # (n_query, n_train)
    allowed = (torch.tensor(train_cell)[None, None, :] ==
               torch.tensor(top_cells)[:, :, None]).any(dim=1)  # (n_query, n_train)
    sims[~allowed] = -float("inf")
    return train_lnglat[sims.argmax(dim=1).numpy()]


def summarize(err_km: np.ndarray, thresholds: list[float]) -> dict:
    out = {"n": len(err_km), "median_km": float(np.median(err_km)), "mean_km": float(err_km.mean())}
    for t in thresholds:
        out[f"pct_within_{t:g}km"] = float((err_km <= t).mean() * 100)
    return out


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--data", required=True, type=Path, help="an --out-dir from embed_images.py")
    g.add_argument("--out", required=True, type=Path, help="folder for results")
    g.add_argument("--models", nargs="+", default=None,
                   help="which embeddings to use (default: every .npy in --data)")
    g.add_argument("--extra-test", type=Path, default=None,
                   help="another embed_images.py folder (e.g. phone photos) evaluated in full")
    g.add_argument("--crs", default="EPSG:26915",
                   help="projected CRS in meters (UTM 15N covers the Twin Cities)")

    g = ap.add_argument_group("split")
    g.add_argument("--split-mode", choices=["random", "block"], default="random",
                   help="random: per image. block: whole grid squares (unseen-area test)")
    g.add_argument("--block-m", type=float, default=100,
                   help="grid square size in meters (block mode only). 100 m at campus scale")
    g.add_argument("--val-frac", type=float, default=0.15)
    g.add_argument("--test-frac", type=float, default=0.15)
    g.add_argument("--buffer-m", type=float, default=0,
                   help="drop training images this close to a val/test image. Careful with dense "
                        "data: at ~14k images on campus, even 10 m drops most of the train set")
    g.add_argument("--split-seed", type=int, default=0,
                   help="change this to get a different split (repeat runs to see variance)")

    g = ap.add_argument_group("geocells")
    g.add_argument("--images-per-cell", type=int, default=30,
                   help="number of cells = n_train / this")
    g.add_argument("--min-cells", type=int, default=5)
    g.add_argument("--cell-center", choices=["centroid", "medoid"], default="centroid")
    g.add_argument("--tau-km", default="auto",
                   help="label-smoothing distance in km, or 'auto' (median spacing between cells). "
                        "PIGEON used 65 (PIGEOTTO) / 75 (PIGEON) at world scale.")

    g = ap.add_argument_group("head training")
    g.add_argument("--feature-norm", choices=["l2", "standardize", "none"], default="standardize",
                   help="see FeatureNorm. With l2, use a larger --lr (about 1e-2)")
    g.add_argument("--lr", type=float, default=3e-4,
                   help="3e-4 suits ~10k training images. With ~1k, use about 3e-3 (fewer steps "
                        "per epoch). Too high shows as train loss rising after epoch 0")
    g.add_argument("--weight-decay", type=float, default=0.01, help="AdamW default, as in PIGEON")
    g.add_argument("--batch-size", type=int, default=64)
    g.add_argument("--max-epochs", type=int, default=500, help="upper limit on epochs")
    g.add_argument("--patience", type=int, default=50,
                   help="stop after this many epochs without val improvement and keep the best "
                        "epoch. 0 = no early stopping: run all --max-epochs, keep the last epoch. "
                        "Keep it generous: val loss can rise for a while early on (see train_head)")
    g.add_argument("--select-on", choices=["loss", "median_km"], default="loss",
                   help="val score used for early stopping and picking the best epoch")
    g.add_argument("--seed", type=int, default=0, help="k-means and head initialization seed")
    g.add_argument("--device", default="cpu", help="cpu is plenty for a linear head")

    g = ap.add_argument_group("evaluation")
    g.add_argument("--refine-topk", type=int, default=3, help="cells searched by pigeon_head_refine")
    g.add_argument("--overfit", type=int, default=0, metavar="N",
                   help="sanity check: train and evaluate on the same N images (e.g. 5), one cell "
                        "per image. Should reach 100%% cell accuracy. 0 = normal run")
    g.add_argument("--thresholds-km", type=float, nargs="+",
                   default=[0.025, 0.05, 0.1, 0.25, 0.5, 1],
                   help="report the %% of guesses within each distance (campus scale: 25 m to 1 km)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "heads").mkdir(exist_ok=True)
    device = torch.device(args.device)

    # ---- 1. Load ------------------------------------------------------------------------
    meta, feats, zs = load_embedding_dir(args.data, args.models)
    models = list(feats)
    print(f"{len(meta)} images, models: {models}")

    if args.overfit:
        # Overfit sanity check: keep N random images and use them as train, val AND test,
        # one geocell per image, no early stopping. A working pipeline should end up putting
        # every image in its own cell (100% cell accuracy, 0 km error). If it can't memorize
        # 5 images, something upstream is broken (misaligned rows, swapped coordinates,
        # constant embeddings, a learning rate far too small, ...).
        n = min(args.overfit, len(meta))
        keep = np.sort(np.random.default_rng(args.split_seed).choice(len(meta), n, replace=False))
        meta = meta.iloc[keep].reset_index(drop=True)
        feats = {m: X[keep] for m, X in feats.items()}
        zs = zs.iloc[keep].reset_index(drop=True) if zs is not None else None
        args.patience, args.extra_test = 0, None
        print(f"OVERFIT MODE: {n} images (rows {meta['row'].tolist()}), used as train = val = test; "
              f"{args.max_epochs} epochs, no early stopping, --extra-test ignored.")
    lnglat = meta[["lng", "lat"]].to_numpy(dtype=np.float64)  # (lng, lat) order, like PIGEON
    proj = Projector(args.crs)
    xy = proj.to_xy(lnglat[:, 0], lnglat[:, 1])

    # ---- 2. Split -----------------------------------------------------------------------
    if args.overfit:
        meta["split"], meta["block_id"] = "overfit", -1
        tr = va = te = pd.Series(True, index=meta.index)
    else:
        tr, va, te = split_main(meta, xy, args)

    # ---- 3. Geocells --------------------------------------------------------------------
    if args.overfit:
        centers_xy = xy.copy()  # one cell per image, centered exactly on it
    else:
        centers_xy = make_geocells(xy[tr], args.images_per_cell, args.min_cells, args.seed,
                                   args.cell_center)
    centers_lnglat = proj.to_lnglat(centers_xy)
    K = len(centers_xy)
    meta["cell"] = nearest_cell(xy, centers_xy)
    n_train_per_cell = np.bincount(meta.loc[tr, "cell"], minlength=K)
    tau = auto_tau_km(centers_lnglat) if args.tau_km == "auto" else float(args.tau_km)
    print(f"{K} geocells (train images per cell: min {n_train_per_cell.min()}, "
          f"median {int(np.median(n_train_per_cell))}, max {n_train_per_cell.max()}); "
          f"tau = {tau:.3f} km")
    pd.DataFrame({"cell_id": range(K), "lng": centers_lnglat[:, 0], "lat": centers_lnglat[:, 1],
                  "n_train": n_train_per_cell}).to_csv(args.out / "geocells.csv", index=False)
    meta.to_csv(args.out / "splits.csv", index=False)

    # Distances from every image to every cell center -> smoothed targets (computed once).
    dist = haversine_km_matrix(torch.tensor(lnglat), torch.tensor(centers_lnglat)).float()
    targets = smoothed_targets(dist, tau)

    # ---- Evaluation sets ----------------------------------------------------------------
    # Each entry: metadata rows, features per model, zero-shot table (or None).
    eval_sets = {("overfit" if args.overfit else "test"): (meta[te].reset_index(drop=True),
                          {m: X[te.to_numpy()] for m, X in feats.items()},
                          zs[te.to_numpy()].reset_index(drop=True) if zs is not None else None)}
    if args.extra_test:
        x_meta, x_feats, x_zs = load_embedding_dir(args.extra_test, models)
        x_lnglat = x_meta[["lng", "lat"]].to_numpy(dtype=np.float64)
        x_meta["cell"] = nearest_cell(proj.to_xy(x_lnglat[:, 0], x_lnglat[:, 1]), centers_xy)
        x_meta["split"] = "extra"
        eval_sets["extra"] = (x_meta, x_feats, x_zs)
        print(f"Extra test set: {len(x_meta)} images from {args.extra_test}")

    results, preds = [], []

    def record(set_name, model, method, m_df, guess_lnglat, extra=None):
        err = haversine_km(m_df["lng"].to_numpy(), m_df["lat"].to_numpy(),
                           guess_lnglat[:, 0], guess_lnglat[:, 1])
        results.append({"eval_set": set_name, "model": model, "method": method,
                        **summarize(err, args.thresholds_km), **(extra or {})})
        preds.append(pd.DataFrame({
            "eval_set": set_name, "model": model, "method": method,
            "row": m_df["row"], "id": m_df["id"],
            "true_lat": m_df["lat"], "true_lng": m_df["lng"],
            "pred_lat": guess_lnglat[:, 1], "pred_lng": guess_lnglat[:, 0], "error_km": err}))

    # Model-independent methods.
    train_lnglat = lnglat[tr.to_numpy()]
    middle = proj.to_lnglat(xy[tr].mean(axis=0, keepdims=True))  # mean in meters -> lng/lat
    for set_name, (m_df, _, zs_df) in eval_sets.items():
        record(set_name, "-", "train_center", m_df, np.repeat(middle, len(m_df), axis=0))
        if zs_df is not None:
            for g in ["global", "aoi"]:
                guess = zs_df[[f"{g}_pred_lng", f"{g}_pred_lat"]].to_numpy()
                record(set_name, "geoclip", f"geoclip_zs_{g}", m_df, guess)

    # ---- 4 + 5. Per model: train the head, then evaluate --------------------------------
    tr_np, va_np = tr.to_numpy(), va.to_numpy()
    train_cell = meta.loc[tr, "cell"].to_numpy()
    for m in models:
        print(f"\n=== {m} ({feats[m].shape[1]}-d) ===")
        norm = FeatureNorm(args.feature_norm).fit(feats[m][tr_np])
        head, hist = train_head(norm(feats[m][tr_np]), targets[torch.tensor(tr_np)],
                                norm(feats[m][va_np]), targets[torch.tensor(va_np)],
                                lnglat[va_np], centers_lnglat, args, device)
        hist.to_csv(args.out / f"history_{m}.csv", index=False)
        torch.save({"state_dict": head.state_dict(), "centers_lnglat": centers_lnglat,
                    "tau_km": tau, "feature_norm": args.feature_norm,
                    "norm_mean": norm.mean, "norm_std": norm.std},
                   args.out / "heads" / f"{m}.pt")

        X_train_raw = feats[m][tr_np]
        for set_name, (m_df, set_feats, _) in eval_sets.items():
            Xq = set_feats[m]
            guess, top = predict_head(head, norm(Xq), centers_lnglat,
                                      max(args.refine_topk, 1), device)
            true_cell = m_df["cell"].to_numpy()
            cell_acc = {"cell_acc_top1": float((top[:, 0] == true_cell).mean() * 100),
                        f"cell_acc_top{top.shape[1]}":
                            float((top == true_cell[:, None]).any(axis=1).mean() * 100)}
            record(set_name, m, "pigeon_head", m_df, guess, cell_acc)
            record(set_name, m, "pigeon_head_refine", m_df,
                   predict_refine(Xq, top, X_train_raw, train_cell, train_lnglat))
            record(set_name, m, "knn", m_df, predict_knn(Xq, X_train_raw, train_lnglat))

    # ---- 6. Save + print ----------------------------------------------------------------
    res = pd.DataFrame(results).sort_values(["eval_set", "median_km"])
    res.to_csv(args.out / "results.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(args.out / "predictions.csv", index=False)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(num_cells=K, tau_km_used=tau, split_counts=meta["split"].value_counts().to_dict(),
                  models=models)
    (args.out / "run_config.json").write_text(json.dumps(config, indent=2))

    show = ["eval_set", "model", "method", "n", "median_km", "mean_km"] + \
           [c for c in res.columns if c.startswith("pct_within") or c.startswith("cell_acc")]
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:.2f}".format):
        print("\n" + res[show].to_string(index=False))
    if args.overfit:
        print("\nOverfit check: pigeon_head should put every image in its own cell.")
        for r in results:
            if r["method"] == "pigeon_head":
                ok = r["cell_acc_top1"] == 100
                print(f"    {r['model']:<12} {'PASS' if ok else 'FAIL'}  cell accuracy "
                      f"{r['cell_acc_top1']:.0f}%, median error {r['median_km']:.3f} km")
        print("    (knn and pigeon_head_refine are 0 km here no matter what: each image finds "
              "itself. If a model FAILs, raise --max-epochs or --lr, then look upstream.)")
    print(f"\nWrote results to {args.out}/")


if __name__ == "__main__":
    main()
