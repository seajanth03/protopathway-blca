#!/usr/bin/env python3
"""
Segmentation evaluation: Dice and IoU of predicted tissue masks vs ground-truth masks.

This is the metric the thesis used (Dice) for its U-Net. You need ground-truth tissue
masks (e.g. drawn in QuPath and exported as binary PNGs, white = tissue). Even 5 to 10
annotated slides give a meaningful sanity score for the texture method.

Predicted masks come from 01_tile_slides.py (outputs/masks/<slide>_mask.png).
Match a ground-truth file named <slide>.png (same stem as the slide).

Dice = 2|A and B| / (|A| + |B|)      IoU = |A and B| / |A or B|

Outputs per-slide and mean Dice/IoU, and writes eval_segmentation.csv.

Run from new_analysis_2026 (example):
    python scripts\\eval_segmentation.py --pred-dir outputs/masks --gt-dir gt
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow required: pip install pillow")


def load_binary(path, size=None):
    im = Image.open(path).convert("L")
    if size is not None and im.size != size:
        im = im.resize(size, Image.NEAREST)
    return (np.asarray(im) > 127)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="outputs/masks", help="predicted *_mask.png")
    ap.add_argument("--gt-dir", required=True, help="ground-truth <slide>.png (white=tissue)")
    ap.add_argument("--out", default="eval_segmentation.csv")
    args = ap.parse_args()

    gt_dir = Path(args.gt_dir); pred_dir = Path(args.pred_dir)
    gts = sorted([p for p in gt_dir.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")])
    if not gts:
        sys.exit(f"no ground-truth masks in {gt_dir.resolve()}")

    rows = []
    for g in gts:
        stem = g.stem
        pred = pred_dir / f"{stem}_mask.png"
        if not pred.exists():
            # tolerate exact-stem predicted masks too
            alt = pred_dir / f"{stem}.png"
            pred = alt if alt.exists() else pred
        if not pred.exists():
            print(f"[skip] {stem}: no predicted mask at {pred}")
            continue
        gt = load_binary(g)
        pr = load_binary(pred, size=(gt.shape[1], gt.shape[0]))   # align pred to gt
        inter = np.logical_and(gt, pr).sum()
        union = np.logical_or(gt, pr).sum()
        a, b = gt.sum(), pr.sum()
        dice = (2 * inter) / (a + b) if (a + b) else 1.0
        iou = inter / union if union else 1.0
        rows.append([stem, round(float(dice), 4), round(float(iou), 4)])
        print(f"  {stem}: Dice={dice:.4f}  IoU={iou:.4f}")

    if not rows:
        sys.exit("no matched mask pairs found")
    md = np.mean([r[1] for r in rows]); mi = np.mean([r[2] for r in rows])
    print(f"\nMEAN over {len(rows)} slides:  Dice={md:.4f}  IoU={mi:.4f}")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["slide", "dice", "iou"]); w.writerows(rows)
        w.writerow(["MEAN", round(float(md), 4), round(float(mi), 4)])
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
