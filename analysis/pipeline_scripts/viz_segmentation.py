#!/usr/bin/env python3
"""
Visualise the texture-segmentation steps for one slide, as a multi-panel figure:

  1. Original thumbnail
  2. Per-tile variance (every candidate tile coloured by its grayscale std)
  3. Threshold (tiles kept where std >= --std-thr, before cleanup)
  4. Neighbour filter (final tiles, isolated dust removed)

This makes the method legible: panel 2 shows that tissue has high variance and
blank glass has near-zero variance, which is what colour thresholding could not see.

Requires: openslide-python, openslide-bin, numpy, pillow, matplotlib
Run from new_analysis_2026, e.g.:
  python scripts\\viz_segmentation.py --slide "data/slides/PATHSSAI ID 10-004-01.ndpi" --out outputs/steps_10-004-01.png
  python scripts\\viz_segmentation.py --slide gtex/dicom/GTEX-1192X --format dicom --out gtex/steps_1192X.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import openslide
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection
except ImportError as e:
    sys.exit(f"missing dependency: {e}")


def open_slide(path, fmt):
    if fmt == "dicom":
        dcms = list(Path(path).glob("*.dcm"))
        path = str(max(dcms, key=lambda p: p.stat().st_size))
    return openslide.OpenSlide(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True)
    ap.add_argument("--format", choices=["ndpi", "dicom"], default="ndpi")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-mag", type=float, default=20.0)
    ap.add_argument("--patch-px", type=int, default=256)
    ap.add_argument("--std-thr", type=float, default=8.0)
    ap.add_argument("--min-neighbors", type=int, default=2)
    ap.add_argument("--fallback-mag", type=float, default=40.0)
    ap.add_argument("--thumb-max", type=int, default=2048)
    args = ap.parse_args()

    slide = open_slide(args.slide, args.format)
    try:
        base = float(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, args.fallback_mag))
    except (TypeError, ValueError):
        base = args.fallback_mag
    W, H = slide.dimensions
    scale = args.thumb_max / max(W, H)
    thumb = slide.get_thumbnail((max(1, int(W * scale)), max(1, int(H * scale)))).convert("RGB")
    tarr = np.asarray(thumb); ts = thumb.size[0] / W
    vth = np.asarray(thumb.convert("HSV"))[..., 2]
    bg = int(np.percentile(vth, 95))
    cand = vth < (bg - 2)
    mh, mw = cand.shape

    ds = base / args.target_mag
    tile = int(round(args.patch_px * ds)) or args.patch_px

    recs = []   # (tx, ty, std) in thumbnail coords
    for y0 in range(0, H - tile + 1, tile):
        for x0 in range(0, W - tile + 1, tile):
            mx0, my0 = int(x0 * ts), int(y0 * ts)
            mx1, my1 = min(int((x0 + tile) * ts), mw), min(int((y0 + tile) * ts), mh)
            if mx1 <= mx0 or my1 <= my0 or cand[my0:my1, mx0:mx1].mean() < 0.02:
                continue
            try:
                reg = slide.read_region((x0, y0), 0, (tile, tile)).convert("L")
            except Exception:
                continue
            std = float(np.asarray(reg, dtype=np.float32).std())
            recs.append((mx0, my0, (mx1 - mx0), (my1 - my0), std, x0 // tile, y0 // tile))
    slide.close()

    kept = [r for r in recs if r[4] >= args.std_thr]
    cells = {(r[5], r[6]) for r in kept}
    final = [r for r in kept if sum((r[5] + dx, r[6] + dy) in cells
             for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)) >= args.min_neighbors]

    fig, ax = plt.subplots(1, 4, figsize=(20, 6), dpi=140)
    titles = ["1. Original slide",
              "2. Per-tile variance",
              f"3. Kept (std >= {args.std_thr:g})  n={len(kept)}",
              f"4. After neighbour filter  n={len(final)}"]
    for a in ax:
        a.imshow(tarr); a.set_xticks([]); a.set_yticks([])
    # panel 2: variance heat
    stds = np.array([r[4] for r in recs])
    norm = plt.Normalize(0, np.percentile(stds, 98) if len(stds) else 1)
    pc = PatchCollection([Rectangle((r[0], r[1]), r[2], r[3]) for r in recs],
                         cmap="viridis", alpha=0.75)
    pc.set_array(stds); pc.set_norm(norm); ax[1].add_collection(pc)
    # panel 3 + 4: tile overlays
    for r in kept:
        ax[2].add_patch(Rectangle((r[0], r[1]), r[2], r[3], fill=False, edgecolor="red", lw=0.5))
    for r in final:
        ax[3].add_patch(Rectangle((r[0], r[1]), r[2], r[3], fill=False, edgecolor="red", lw=0.5))
    for a, t in zip(ax, titles):
        a.set_title(t, fontsize=13, color="#1F2A37")
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"saved {args.out}  | candidates {len(recs)}, kept {len(kept)}, final {len(final)}")


if __name__ == "__main__":
    main()
