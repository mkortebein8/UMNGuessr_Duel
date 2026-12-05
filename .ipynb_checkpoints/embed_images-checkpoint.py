"""
embed_images.py  --  Step 1 of 2: turn every image into one embedding vector per CLIP model.

WHAT THIS SCRIPT DOES
    Each image goes through each (frozen) image encoder once, and the resulting vector is
    saved to disk. Nothing is trained here; train_eval.py does the training.

    Models (the keys you pass to --models):
      clip        openai/clip-vit-large-patch14-336   Plain CLIP with no geographic training: the
                                                      baseline. Same architecture StreetCLIP started
                                                      from, so it isolates what StreetCLIP's
                                                      geographic pretraining adds.
      streetclip  geolocal/StreetCLIP                 CLIP further pretrained on ~1.1M street-level
                                                      images by the PIGEON authors.
      geoclip     GeoCLIP image encoder               Frozen plain CLIP ViT-L/14 (224 px) followed by
                                                      GeoCLIP's trained 768 -> 768 -> 512 MLP.

    How the vector is computed
      clip / streetclip: exactly like PIGEON's CLIPEmbedding (models/clip_embedder.py):
          average of the vision transformer's last_hidden_state over ALL tokens
          (1 CLS token + 576 patch tokens at 336 px) -> 1024 numbers.
      geoclip: GeoCLIP's image_encoder output (the MLP output) -> 512 numbers.
          This is the only part of GeoCLIP's image side that GeoCLIP trained.

    GeoCLIP zero-shot (no training at all, a baseline for train_eval.py)
      GeoCLIP can also guess a location by itself: it encodes a "gallery" of candidate GPS
      points with its location encoder and picks the point most similar to the image.
      Two galleries are used:
        global  GeoCLIP's built-in 100K points worldwide (what GeoCLIP.predict() uses).
                Few of them fall in the Twin Cities, so expect large errors.
        aoi     a regular grid of points over the bounding box of YOUR images
                (--aoi-grid-m spacing, --aoi-pad-km padding). Fairer at city scale.
                It uses the extent of all images (test included), but only the extent.

INPUT
    --metadata    CSV with at least the columns: image_path, lat, lng   (optional: id)
    --image-root  folder that image_path is relative to (default: the CSV's folder)

OUTPUT (in --out-dir)
    metadata.csv          the images that were embedded, in order. Row i of this file is row i
                          of every .npy file. train_eval.py relies on that alignment.
    <model>.npy           float32 array, shape (num_images, dim). Raw: NOT normalized.
                          (train_eval.py decides how to normalize.)
    <model>_info.json     what produced the .npy (model id, dim, pooling, image size)
    geoclip_zeroshot.csv  GeoCLIP zero-shot predictions (only if geoclip is in --models)

Run it once per image set, e.g. once for the Street View images and once for your own phone
photos, each into its own --out-dir:
    python embed_images.py --metadata streetview.csv --out-dir emb/streetview
    python embed_images.py --metadata phone.csv      --out-dir emb/phone

Requirements (one environment for both scripts, Python 3.11+ because of GeoCLIP):
    pip install torch torchvision transformers pillow pandas numpy tqdm scikit-learn pyproj
    pip install git+https://github.com/VicenteVivan/geo-clip
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Hugging Face model ids for the two models that go through the plain `transformers` path.
HF_CLIP_MODELS = {
    "clip": "openai/clip-vit-large-patch14-336",
    "streetclip": "geolocal/StreetCLIP",
}
ALL_MODELS = ["geoclip", "streetclip", "clip"]


# ----------------------------------------------------------------------------------------
# 1. Reading the image list
# ----------------------------------------------------------------------------------------

def load_metadata(csv_path: Path, image_root: Path, skip_bad: bool) -> pd.DataFrame:
    """Read the CSV, check it, resolve image paths, and drop/complain about bad rows."""
    # Reads the csv referencing Mapillary API images
    df = pd.read_csv(csv_path)

    # Checks to make columns image_path, lat, and lng columns exist in the csv
    missing = {"image_path", "lat", "lng"} - set(df.columns)
    if missing:
        sys.exit(f"{csv_path} is missing column(s): {sorted(missing)}. "
                 "Rename your columns to image_path, lat, lng.")

    # If there isn't an id column, use row number as id.
    if "id" not in df.columns:
        df["id"] = np.arange(len(df))

    # Drops rows with null image_path, lat, or lng values
    before = len(df)
    df = df.dropna(subset=["image_path", "lat", "lng"]).reset_index(drop=True)
    if len(df) < before:
        print(f"Dropped {before - len(df)} rows with an empty image_path/lat/lng.")

    # Catches a lat/long mismatch (lat,lng instead of lng,lat). If any abs(lat) is above 90 embedding stops.
    if (df["lat"].abs() > 90).any():
        sys.exit("Some 'lat' values are outside [-90, 90]. Are lat and lng swapped?")

    # Turn image_path into an absolute path.
    def resolve(p: str) -> Path:
        p = Path(p)
        return p if p.is_absolute() else image_root / p

    # Add absolute path to the image df
    df["abs_path"] = [str(resolve(p)) for p in df["image_path"]]

    # Check every file exists and opens
    bad = []
    for idx, p in enumerate(tqdm(df["abs_path"], desc="Checking images")):
        try:
            with Image.open(p) as img:
                img.verify()  # checks image integrity without opening whole thing
        except Exception as e:  # missing file, truncated file, not an image, etc.
            bad.append((idx, p, type(e).__name__))

    # If there are bad files...
    if bad:
        # Prints the number of them
        print(f"{len(bad)} image(s) could not be opened, e.g.:")
        # Print up to five bad images and their error
        for _, p, err in bad[:5]:
            print(f"    {err}: {p}")
        # If hyperparameter skip_bad is False, exit
        if not skip_bad:
            sys.exit("Fix them, or rerun with --skip-bad to leave them out.")
        
        # Else drop bad images from df
        df = df.drop(index=[i for i, _, _ in bad]).reset_index(drop=True)
        print(f"Continuing with {len(df)} images.")

    return df


class ImageList(Dataset):
    """Loads images from disk as RGB PIL images. Each model's own processor does the resizing."""

    # Sets class variable paths to a list of string image paths
    def __init__(self, paths: list[str]):
        self.paths = paths

    # Defines method which returns length of self.paths
    def __len__(self) -> int:
        return len(self.paths)

    # Retrieves an Image.Image object from self.paths given an index
    def __getitem__(self, i: int) -> Image.Image:
        with Image.open(self.paths[i]) as img:
            # applies rotation from EXIF metadata (i.e. so portrait picture isn't fed sideways)
            img = ImageOps.exif_transpose(img)
            # If not in RGB convert to RGB
            return img.convert("RGB")

# Used when passing function to collate_fn in DataLoader
def collate_pil(batch: list[Image.Image]) -> list[Image.Image]:
    """Keeps each batch as a list of plain PIL images."""
    return batch


# ----------------------------------------------------------------------------------------
# 2. The embedders: one class per kind of model. Each is called on a list of PIL images and
#    returns a (batch, dim) tensor.
# ----------------------------------------------------------------------------------------

def _crop_side(processor) -> int | str:
    """Square crop size the image processor object resizes to (336 for these models).
    Only for the log/info file, not used for embeddings."""
    # If processor has an attribute called crop_size it returns that, else returns None
    crop = getattr(processor, "crop_size", None)
    # get references two function for different ways to get height depending on the version of transformers
    for get in (lambda c: c["height"], lambda c: c.height):
        try:
            return int(get(crop))
        except Exception:
            pass
    # All else fails return str representation of crop
    return str(crop)


class HFCLIPEmbedder:
    """Plain CLIP or StreetCLIP, pooled exactly like PIGEON's CLIPEmbedding._get_embedding."""

    def __init__(self, model_id: str, device: torch.device):
        from transformers import CLIPImageProcessor, CLIPVisionModel

        self.device = device
        # CLIPImageProcessor: resize the short side, center-crop to a square (336 px for these
        # two models), scale to [0, 1], normalize with CLIP's mean/std.
        self.processor = CLIPImageProcessor.from_pretrained(model_id)
        # CLIPVisionModel = only the image part of CLIP (no text encoder, no projection layer).
        self.model = CLIPVisionModel.from_pretrained(model_id).to(device).eval()
        self.dim = self.model.config.hidden_size  # 1024 for ViT-L
        self.image_size = _crop_side(self.processor)
        self.info = {"model_id": model_id, "dim": self.dim, "image_size": self.image_size,
                     "pooling": "mean of last_hidden_state over all tokens (PIGEON CLIPEmbedding)"}

    @torch.no_grad()
    def __call__(self, images: list[Image.Image]) -> torch.Tensor:
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        # last_hidden_state: (batch, tokens, 1024). tokens = 1 CLS + (336/14)^2 = 577.
        hidden = self.model(pixel_values=pixels).last_hidden_state
        # PIGEON: torch.mean(outputs.last_hidden_state, dim=1). The variable there is called
        # cls_token_embedding, but it averages every token, CLS included.
        return hidden.mean(dim=1)


class GeoCLIPEmbedder:
    """GeoCLIP's image encoder, plus GeoCLIP's own zero-shot location guess."""

    def __init__(self, device: torch.device):
        from geoclip import GeoCLIP

        self.device = device
        # Loads frozen openai/clip-vit-large-patch14 + GeoCLIP's trained MLP, location encoder,
        # and the 100K-point GPS gallery (stored as (lat, lon)).
        self.model = GeoCLIP().to(device).eval()
        self.dim = 512
        self.info = {"model_id": "GeoCLIP (VicenteVivan/geo-clip)", "dim": self.dim,
                     "image_size": 224,
                     "pooling": "GeoCLIP image_encoder output (CLIP projection -> GeoCLIP MLP)"}

    @torch.no_grad()
    def __call__(self, images: list[Image.Image]) -> torch.Tensor:
        enc = self.model.image_encoder
        pixels = enc.preprocess_image(images).to(self.device)  # CLIP processor, 224 px
        return enc(pixels)  # (batch, 512), unnormalized, exactly what GeoCLIP.forward starts from

    @torch.no_grad()
    def encode_gallery(self, latlon: torch.Tensor, chunk: int = 10_000) -> torch.Tensor:
        """Run GPS points through GeoCLIP's location encoder. latlon: (M, 2) in (lat, lon) order,
        which is the order GeoCLIP's location encoder expects. Returns unit-length (M, 512)."""
        feats = []
        for i in range(0, len(latlon), chunk):
            f = self.model.location_encoder(latlon[i:i + chunk].to(self.device))
            feats.append(F.normalize(f, dim=1))
        return torch.cat(feats)

    @staticmethod
    def zero_shot(image_feats: torch.Tensor, gallery_feats: torch.Tensor) -> torch.Tensor:
        """Index of the most similar gallery point for each image.

        GeoCLIP.forward computes logit_scale * cosine(image, location) and then a softmax.
        Neither the positive scale nor the softmax changes which point is largest, so the
        argmax of the cosine similarity gives the same top-1 guess as GeoCLIP.predict()."""
        sims = F.normalize(image_feats, dim=1) @ gallery_feats.T  # (batch, M)
        return sims.argmax(dim=1)


def aoi_grid(lat: np.ndarray, lng: np.ndarray, spacing_m: float, pad_km: float) -> torch.Tensor:
    """Regular grid of (lat, lon) points covering the images' bounding box plus padding.
    Simple degrees-per-meter conversion; accurate enough at metro scale."""
    m_per_deg_lat = 111_320.0
    m_per_deg_lng = 111_320.0 * math.cos(math.radians(float(np.mean(lat))))
    pad_lat = pad_km * 1000 / m_per_deg_lat
    pad_lng = pad_km * 1000 / m_per_deg_lng
    lats = np.arange(lat.min() - pad_lat, lat.max() + pad_lat, spacing_m / m_per_deg_lat)
    lngs = np.arange(lng.min() - pad_lng, lng.max() + pad_lng, spacing_m / m_per_deg_lng)
    grid_lat, grid_lng = np.meshgrid(lats, lngs, indexing="ij")
    pts = np.stack([grid_lat.ravel(), grid_lng.ravel()], axis=1)
    return torch.tensor(pts, dtype=torch.float32)


# ----------------------------------------------------------------------------------------
# 3. Main loop: one full pass over the images per model.
# ----------------------------------------------------------------------------------------

def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")  # Apple-silicon Mac
    return torch.device("cpu")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--metadata", required=True, type=Path,
                    help="CSV with image_path, lat, lng (optional id)")
    ap.add_argument("--image-root", type=Path, default=None,
                    help="folder image_path is relative to (default: the CSV's folder)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--batch-size", type=int, default=32,
                    help="lower it if you run out of GPU memory")
    ap.add_argument("--num-workers", type=int, default=4,
                    help="background processes reading images from disk (0 = none)")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--skip-bad", action="store_true",
                    help="leave out images that are missing or can't be opened")
    ap.add_argument("--no-zeroshot", action="store_true",
                    help="skip GeoCLIP's zero-shot predictions")
    ap.add_argument("--aoi-grid-m", type=float, default=250.0,
                    help="spacing of the AOI zero-shot gallery grid, in meters")
    ap.add_argument("--aoi-pad-km", type=float, default=2.0,
                    help="padding around the images' bounding box for the AOI gallery")
    args = ap.parse_args()

    image_root = args.image_root or args.metadata.parent
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    print(f"Device: {device}")

    df = load_metadata(args.metadata, image_root, args.skip_bad)
    if len(df) == 0:
        sys.exit("No usable images.")

    # Save the row order now. Every .npy below follows it.
    df.insert(0, "row", np.arange(len(df)))
    df.drop(columns=["abs_path"]).to_csv(args.out_dir / "metadata.csv", index=False)
    print(f"{len(df)} images -> {args.out_dir / 'metadata.csv'}")

    loader_kwargs = dict(batch_size=args.batch_size, shuffle=False,  # shuffle=False keeps order
                         num_workers=args.num_workers, collate_fn=collate_pil)

    for key in args.models:
        print(f"\n=== {key} ===")
        if key == "geoclip":
            embedder = GeoCLIPEmbedder(device)
        else:
            embedder = HFCLIPEmbedder(HF_CLIP_MODELS[key], device)
        print(json.dumps(embedder.info, indent=2))

        # Zero-shot galleries (GeoCLIP only): encode each gallery once, reuse for every batch.
        galleries = {}
        if key == "geoclip" and not args.no_zeroshot:
            global_latlon = embedder.model.gps_gallery.detach().cpu()
            grid_latlon = aoi_grid(df["lat"].to_numpy(), df["lng"].to_numpy(),
                                   args.aoi_grid_m, args.aoi_pad_km)
            for name, latlon in [("global", global_latlon), ("aoi", grid_latlon)]:
                print(f"Encoding {name} gallery ({len(latlon):,} points) ...")
                galleries[name] = (latlon, embedder.encode_gallery(latlon))
        zs_index = {name: [] for name in galleries}

        chunks = []
        loader = DataLoader(ImageList(df["abs_path"].tolist()), **loader_kwargs)
        for images in tqdm(loader, desc=f"Embedding ({key})"):
            emb = embedder(images)
            chunks.append(emb.float().cpu())
            for name, (_, gfeats) in galleries.items():
                zs_index[name].append(embedder.zero_shot(emb, gfeats).cpu())

        arr = torch.cat(chunks).numpy().astype(np.float32)
        if not np.isfinite(arr).all():
            sys.exit(f"{key}: embeddings contain NaN/inf. Something went wrong.")
        assert arr.shape == (len(df), embedder.dim), arr.shape  # alignment with metadata.csv

        np.save(args.out_dir / f"{key}.npy", arr)
        info = dict(embedder.info, num_images=len(df),
                    norm_mean=float(np.linalg.norm(arr, axis=1).mean()))
        (args.out_dir / f"{key}_info.json").write_text(json.dumps(info, indent=2))
        print(f"Saved {arr.shape} -> {args.out_dir / (key + '.npy')}")

        if galleries:
            zs = pd.DataFrame({"row": df["row"], "id": df["id"]})
            for name, (latlon, _) in galleries.items():
                best = torch.cat(zs_index[name])
                zs[f"{name}_pred_lat"] = latlon[best, 0].numpy()
                zs[f"{name}_pred_lng"] = latlon[best, 1].numpy()
            zs.to_csv(args.out_dir / "geoclip_zeroshot.csv", index=False)
            print(f"Saved zero-shot predictions -> {args.out_dir / 'geoclip_zeroshot.csv'}")

        # Free GPU memory before loading the next ViT-L.
        del embedder, galleries
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nDone.")


if __name__ == "__main__":
    main()
