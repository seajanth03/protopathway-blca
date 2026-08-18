#!/usr/bin/env python3
"""
Stage 2: UNI2-h feature extraction.

Reads the tile coordinates produced by 01_tile_slides.py, pulls each tile from the
slide at native resolution, runs the UNI2-h pathology foundation model, and saves one
.h5 per slide containing a [N_tiles, 1536] feature matrix plus tile coordinates. This
is the same embedding format the supervisor's reference outputs use, and the input the
prototype encoder (stage 3) consumes.

UNI2-h is gated on Hugging Face. Two ways to provide it:
  A) HF hub (needs an account with UNI2-h access): run `huggingface-cli login` first.
  B) Local weights: pass --checkpoint path\\to\\pytorch_model.bin (e.g. from supervisor).

Requires: pip install timm h5py   (torch, openslide, numpy, pillow already present)

Examples:
  # GTEx DICOM slides, tiles from the gtex run:
  python scripts\\02_extract_features.py --slides gtex/dicom --format dicom \\
      --tiles-dir gtex/tiling_out/tiles --out-h5 gtex/embeddings
  # your salivary ndpi slides:
  python scripts\\02_extract_features.py --slides data/slides --format ndpi \\
      --tiles-dir outputs/tiles --out-h5 outputs/embeddings
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

try:
    import openslide
    import torch
    from PIL import Image
except ImportError as e:
    sys.exit(f"missing dependency: {e}")


def collect_slides(slides_dir, fmt):
    slides_dir = Path(slides_dir)
    out = []
    if fmt == "ndpi":
        for p in sorted(slides_dir.glob("*.ndpi")):
            out.append((p.stem, str(p)))
    else:
        for sdir in sorted({d.parent for d in slides_dir.rglob("*.dcm")}):
            dcms = list(sdir.glob("*.dcm"))
            if dcms:
                base = max(dcms, key=lambda p: p.stat().st_size)
                donor = next((p for p in sdir.parts if p.startswith("GTEX-")), sdir.name)
                out.append((donor, str(base)))
    return out


def load_encoder(encoder, checkpoint, device):
    """Return (model, kind). kind drives the forward pass in embed()."""
    if encoder == "phikon":
        from transformers import AutoModel
        model = AutoModel.from_pretrained("owkin/phikon")
        model.eval().to(device)
        print("[model] loaded Phikon (open, 768-dim) -- for preliminary development")
        return model, "phikon"

    # UNI2-h (gated)
    import timm
    kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
              embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
              mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
              reg_tokens=8, dynamic_img_size=True)
    if checkpoint:
        model = timm.create_model("vit_giant_patch14_224", pretrained=False, **kw)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
        print(f"[model] loaded UNI2-h from local checkpoint {checkpoint}")
    else:
        model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw)
        print("[model] loaded UNI2-h from Hugging Face hub")
    model.eval().to(device)
    return model, "uni2h"


def embed(model, kind, x):
    if kind == "phikon":
        return model(pixel_values=x).last_hidden_state[:, 0, :]   # CLS token, 768-d
    return model(x)                                               # UNI2-h, 1536-d


# ImageNet normalisation (UNI2-h preprocessing)
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_batch(pil_tiles, device):
    arr = np.stack([np.asarray(t.resize((224, 224)), dtype=np.float32) / 255.0
                    for t in pil_tiles])           # [B,224,224,3]
    x = torch.from_numpy(arr).permute(0, 3, 1, 2)  # [B,3,224,224]
    x = (x - _MEAN) / _STD
    return x.to(device)


def read_tiles_csv(path):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return [(int(row["x_level0"]), int(row["y_level0"]), int(row["tile_size_level0"]))
                for row in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", required=True)
    ap.add_argument("--format", choices=["ndpi", "dicom"], default="ndpi")
    ap.add_argument("--tiles-dir", required=True, help="folder with {slide}_tiles.csv")
    ap.add_argument("--out-h5", required=True)
    ap.add_argument("--checkpoint", default=None, help="local UNI2-h pytorch_model.bin (optional)")
    ap.add_argument("--encoder", choices=["uni2h", "phikon"], default="uni2h",
                    help="uni2h = gated (needs access/checkpoint); phikon = open, no login (768-d)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-tiles", type=int, default=0,
                    help="randomly sample at most this many tiles per slide (0 = all). "
                         "Use e.g. 800 for a fast development run.")
    args = ap.parse_args()

    try:
        import h5py
    except ImportError:
        sys.exit("h5py not installed. Run: pip install h5py")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model, kind = load_encoder(args.encoder, args.checkpoint, device)

    out_dir = Path(args.out_h5)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = Path(args.tiles_dir)

    for name, spath in collect_slides(args.slides, args.format):
        csv_path = tiles_dir / f"{name}_tiles.csv"
        if not csv_path.exists():
            print(f"[skip] {name}: no tiles csv at {csv_path}")
            continue
        coords = read_tiles_csv(csv_path)
        if not coords:
            print(f"[skip] {name}: 0 tiles")
            continue
        if args.max_tiles and len(coords) > args.max_tiles:
            import random
            random.seed(0)
            coords = random.sample(coords, args.max_tiles)
        slide = openslide.OpenSlide(spath)
        feats, kept = [], []
        buf = []
        print(f"[..] {name}: {len(coords)} tiles")
        for i, (x, y, t) in enumerate(coords):
            region = slide.read_region((x, y), 0, (t, t)).convert("RGB")
            buf.append((region, (x, y)))
            if len(buf) == args.batch_size or i == len(coords) - 1:
                with torch.inference_mode():
                    emb = embed(model, kind, to_batch([b[0] for b in buf], device))
                feats.append(emb.float().cpu().numpy())
                kept.extend([b[1] for b in buf])
                buf = []
                print(f"\r     {i + 1}/{len(coords)} tiles", end="", flush=True)
        print()
        slide.close()
        F = np.concatenate(feats, axis=0).astype(np.float32)
        C = np.asarray(kept, dtype=np.int64)
        with h5py.File(out_dir / f"{name}.h5", "w") as h:
            h.create_dataset("features", data=F)
            h.create_dataset("coords", data=C)
        print(f"     wrote {F.shape[0]} x {F.shape[1]} -> {name}.h5")

    print(f"\nDone. Embeddings in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
