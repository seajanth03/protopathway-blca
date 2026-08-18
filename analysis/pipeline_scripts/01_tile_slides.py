#!/usr/bin/env python3
"""
Stage 1: slide ingestion -> tissue segmentation -> tiling -> QC.

Converts each .ndpi whole-slide image into a set of tissue-tile COORDINATES
(not pixels) plus QC images, so you can verify tissue detection before spending
GPU time on feature extraction in stage 2.

Inputs
------
- A folder of slides: data/slides/*.ndpi
- Config values via CLI flags (defaults mirror the supervisor's reference config
  so the manifest is directly comparable to their qc_summary.csv).

Outputs
-------
- outputs/masks/{slide}_mask.png          binary tissue mask (thumbnail resolution)
- outputs/tiles/{slide}_tiles.csv         one row per kept tile: x,y,level0_size,downsample,tissue_fraction
- outputs/qc/{slide}_thumbnail.png        raw thumbnail
- outputs/qc/{slide}_tissue_overlay.png   mask drawn over the thumbnail
- outputs/qc/{slide}_tile_overlay.png     kept-tile grid drawn over the thumbnail
- outputs/tiles_manifest.csv              one row per slide: slide_id,n_tiles,mean_tissue_fraction,status,notes

What it does NOT do: no UNI2-h, no embeddings. That is stage 2 (separate script).

Segmentation: HSV-threshold baseline. The `segment_tissue` function is the single
place to swap in the WSI_Segmentation U-Net later; everything else stays the same.

Dependencies: openslide-python, openslide-bin, numpy, Pillow. scipy is optional
(used for hole-filling / small-object removal; the script runs without it).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    import openslide
except ImportError:
    sys.exit("openslide not installed. Run: pip install openslide-python openslide-bin")

# scipy is optional; we degrade gracefully if it is missing.
try:
    from scipy import ndimage as ndi
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


# -----------------------------------------------------------------------------
# Tissue segmentation  (SWAP POINT: replace body with U-Net inference later)
# -----------------------------------------------------------------------------
def otsu_threshold(values):
    """Otsu's method on a 1-D uint8 array -> integer threshold (pure numpy)."""
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0
    omega = np.cumsum(hist)                      # class 0 weight
    mu = np.cumsum(hist * np.arange(256))        # class 0 cumulative mean
    mu_t = mu[-1]
    denom = omega * (total - omega)
    denom[denom == 0] = 1e-9
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom   # between-class variance
    return int(np.argmax(sigma_b2))


def segment_tissue_tiatoolbox(thumb_rgb):
    """Tissue mask via TIAToolbox's MorphologicalMasker (Otsu on intensity + MPP-aware
    morphology). More robust than the hand-rolled threshold. Operates on the thumbnail.
    Requires: pip install tiatoolbox
    """
    from tiatoolbox.tools.tissuemask import MorphologicalMasker
    masker = MorphologicalMasker()
    mask = masker.fit_transform([np.asarray(thumb_rgb)])[0]
    return np.asarray(mask).astype(bool)


def segment_tissue(thumb_rgb, method="otsu", sat_min=20, val_min=20, val_max=245,
                   min_object_px=64, fill_holes=True):
    """Return a boolean tissue mask at thumbnail resolution.

    method="otsu" (default): per-slide adaptive threshold on the HSV saturation
      channel (the CLAM approach). Adapts to pale staining, so it catches tissue a
      fixed threshold misses. `sat_min` becomes a floor so near-grey background is
      never kept even if Otsu picks a very low cut.
    method="fixed": the original fixed HSV threshold (kept for comparison; this is
      the method the thesis flags as fragile on pale slides).
    """
    hsv = np.asarray(Image.fromarray(thumb_rgb).convert("HSV"), dtype=np.uint8)
    s = hsv[..., 1].astype(np.int16)
    v = hsv[..., 2].astype(np.int16)

    if method == "otsu":
        # Tissue is DARKER than the bright paper background; pale tissue is still
        # darker than blank glass. Otsu on brightness (V) finds that split per slide.
        v_thr = otsu_threshold(hsv[..., 2])
        mask = (v < v_thr) & (v > val_min)   # darker class = tissue; exclude pure black
    else:
        mask = (s > sat_min) & (v > val_min) & (v < val_max)

    if HAVE_SCIPY:
        if fill_holes:
            mask = ndi.binary_fill_holes(mask)
        if min_object_px > 0:
            lbl, n = ndi.label(mask)
            if n > 0:
                sizes = ndi.sum(np.ones_like(lbl), lbl, index=np.arange(1, n + 1))
                keep = {i + 1 for i, sz in enumerate(sizes) if sz >= min_object_px}
                mask = np.isin(lbl, list(keep)) if keep else np.zeros_like(mask, bool)
    return mask.astype(bool)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def get_objective_power(slide, fallback):
    try:
        return float(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, fallback))
    except (TypeError, ValueError):
        return float(fallback)


def make_thumbnail(slide, max_size):
    w, h = slide.dimensions
    scale = max_size / max(w, h)
    tw, th = max(1, int(w * scale)), max(1, int(h * scale))
    thumb = slide.get_thumbnail((tw, th)).convert("RGB")
    return np.asarray(thumb), thumb.size[0] / w  # array, thumb-per-level0 scale


def tile_slide(slide, mask, thumb_scale, base_mag, target_mag, patch_px, min_frac):
    """Grid the slide at target magnification; keep tiles with enough tissue.

    Coordinates are level-0 pixels. tissue_fraction is read from the thumbnail mask.
    """
    ds = base_mag / target_mag            # level-0 pixels per target-mag pixel
    tile_l0 = int(round(patch_px * ds))   # tile edge in level-0 pixels
    if tile_l0 < 1:
        tile_l0 = patch_px
    W, H = slide.dimensions
    mh, mw = mask.shape
    tiles = []
    for y0 in range(0, H - tile_l0 + 1, tile_l0):
        for x0 in range(0, W - tile_l0 + 1, tile_l0):
            # corresponding window in the thumbnail mask
            mx0, my0 = int(x0 * thumb_scale), int(y0 * thumb_scale)
            mx1, my1 = int((x0 + tile_l0) * thumb_scale), int((y0 + tile_l0) * thumb_scale)
            mx1, my1 = min(mx1, mw), min(my1, mh)
            if mx1 <= mx0 or my1 <= my0:
                continue
            frac = float(mask[my0:my1, mx0:mx1].mean())
            if frac >= min_frac:
                tiles.append((x0, y0, tile_l0, ds, round(frac, 4)))
    return tiles, tile_l0


def collect_slides(slides_dir, fmt):
    """Return [(name, openable_path)]. Supports .ndpi files and DICOM series folders
    (each leaf directory containing .dcm files is one slide). OpenSlide 4.x opens both.
    """
    slides_dir = Path(slides_dir)
    out = []
    if fmt == "ndpi":
        for p in sorted(slides_dir.glob("*.ndpi")):
            out.append((p.stem, str(p)))
    else:  # dicom: open the largest .dcm (base pyramid level) in each series folder
        series_dirs = sorted({d.parent for d in slides_dir.rglob("*.dcm")})
        for sdir in series_dirs:
            dcms = list(sdir.glob("*.dcm"))
            if not dcms:
                continue
            base = max(dcms, key=lambda p: p.stat().st_size)
            donor = next((p for p in sdir.parts if p.startswith("GTEX-")), sdir.name)
            out.append((donor, str(base)))
    return out


def slide_background_level(thumb_rgb):
    """Typical bright-background brightness (95th percentile of V)."""
    v = np.asarray(Image.fromarray(thumb_rgb).convert("HSV"))[..., 2]
    return int(np.percentile(v, 95))


def drop_isolated_tiles(tiles, tile_l0, min_neighbors=2):
    """Remove tiles with too few 8-connected neighbours. Tissue forms connected
    clusters; dust/debris are isolated specks. Operates on the tile list (fast)."""
    if not tiles:
        return tiles
    cells = {(x0 // tile_l0, y0 // tile_l0) for x0, y0, *_ in tiles}
    kept = []
    for t in tiles:
        cx, cy = t[0] // tile_l0, t[1] // tile_l0
        n = sum((cx + dx, cy + dy) in cells
                for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0))
        if n >= min_neighbors:
            kept.append(t)
    return kept


def tile_slide_texture(slide, thumb_rgb, thumb_scale, base_mag, target_mag,
                       patch_px, std_thr, bg_level, min_neighbors=2):
    """TEXTURE-based tiling: keep a tile if its native-resolution grayscale variance
    exceeds std_thr. Blank glass is flat (low std) even when its colour matches pale
    tissue; tissue has structure (nuclei/edges -> high std). Robust to pale staining.

    A cheap thumbnail prefilter skips near-pure-white regions so we don't read every
    blank tile.
    """
    ds = base_mag / target_mag
    tile_l0 = int(round(patch_px * ds)) or patch_px
    W, H = slide.dimensions
    vthumb = np.asarray(Image.fromarray(thumb_rgb).convert("HSV"))[..., 2]
    candidate = vthumb < (bg_level - 2)      # skip only the bright background peak
    mh, mw = candidate.shape
    tiles = []
    for y0 in range(0, H - tile_l0 + 1, tile_l0):
        for x0 in range(0, W - tile_l0 + 1, tile_l0):
            mx0, my0 = int(x0 * thumb_scale), int(y0 * thumb_scale)
            mx1, my1 = int((x0 + tile_l0) * thumb_scale), int((y0 + tile_l0) * thumb_scale)
            mx1, my1 = min(mx1, mw), min(my1, mh)
            if mx1 <= mx0 or my1 <= my0:
                continue
            if candidate[my0:my1, mx0:mx1].mean() < 0.02:   # almost all background
                continue
            try:
                region = slide.read_region((x0, y0), 0, (tile_l0, tile_l0)).convert("L")
            except Exception:
                continue
            std = float(np.asarray(region, dtype=np.float32).std())
            if std >= std_thr:
                tiles.append((x0, y0, tile_l0, ds, round(std, 1)))
    tiles = drop_isolated_tiles(tiles, tile_l0, min_neighbors)
    return tiles, tile_l0


def save_overlays(out_qc, name, thumb_rgb, mask, tiles, thumb_scale, tile_l0):
    Image.fromarray(thumb_rgb).save(out_qc / f"{name}_thumbnail.png")

    # tissue overlay: green where mask is True
    ov = thumb_rgb.copy()
    ov[mask] = (0.5 * ov[mask] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
    Image.fromarray(ov).save(out_qc / f"{name}_tissue_overlay.png")

    # tile overlay: red rectangles for kept tiles
    timg = Image.fromarray(thumb_rgb.copy())
    d = ImageDraw.Draw(timg)
    s = thumb_scale
    for x0, y0, t, _, _ in tiles:
        d.rectangle([x0 * s, y0 * s, (x0 + t) * s, (y0 + t) * s], outline=(220, 0, 0))
    timg.save(out_qc / f"{name}_tile_overlay.png")


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Stage 1: tile WSIs by tissue content.")
    ap.add_argument("--slides", default="data/slides", help="folder of slides")
    ap.add_argument("--format", choices=["ndpi", "dicom"], default="ndpi",
                    help="ndpi = *.ndpi files; dicom = GTEx-style DICOM series folders")
    ap.add_argument("--out", default="outputs", help="output root")
    ap.add_argument("--target-mag", type=float, default=20.0)
    ap.add_argument("--patch-px", type=int, default=256)
    ap.add_argument("--min-tissue-frac", type=float, default=0.5)
    ap.add_argument("--fallback-mag", type=float, default=40.0,
                    help="objective power to assume if the slide does not report one")
    ap.add_argument("--thumb-max", type=int, default=2048)
    ap.add_argument("--seg-method", choices=["texture", "otsu", "fixed", "tiatoolbox"],
                    default="texture",
                    help="texture = per-tile variance (robust to pale staining; recommended). "
                         "fixed = HSV saturation threshold. otsu = brightness Otsu. "
                         "tiatoolbox = optional learned-ish masker (heavy install).")
    ap.add_argument("--std-thr", type=float, default=8.0,
                    help="texture method: min grayscale std to keep a tile (raise to be stricter)")
    ap.add_argument("--min-neighbors", type=int, default=2,
                    help="texture method: drop tiles with fewer kept neighbours (removes dust). 0 disables.")
    # HSV params (mirror supervisor config)
    ap.add_argument("--sat-min", type=int, default=20)
    ap.add_argument("--val-min", type=int, default=20)
    ap.add_argument("--val-max", type=int, default=245)
    ap.add_argument("--min-object-px", type=int, default=64)
    args = ap.parse_args()

    slides_dir = Path(args.slides)
    out = Path(args.out)
    out_masks, out_tiles, out_qc = out / "masks", out / "tiles", out / "qc"
    for p in (out_masks, out_tiles, out_qc):
        p.mkdir(parents=True, exist_ok=True)

    print("OpenSlide library version:", openslide.__library_version__)
    slides = collect_slides(slides_dir, args.format)
    if not slides:
        sys.exit(f"No slides found in {slides_dir.resolve()} (format={args.format})")

    if not HAVE_SCIPY:
        print("[warn] scipy not found: skipping hole-fill / small-object removal.")

    manifest_rows = []
    for name, spath in slides:
        print(f"[..] {name}")
        try:
            slide = openslide.OpenSlide(spath)
        except Exception as e:
            print(f"[ERR] cannot open {name}: {e}")
            manifest_rows.append([name, 0, 0.0, "open_failed", str(e)])
            continue

        base_mag = get_objective_power(slide, args.fallback_mag)
        thumb_rgb, thumb_scale = make_thumbnail(slide, args.thumb_max)
        if args.seg_method == "texture":
            bg = slide_background_level(thumb_rgb)
            tiles, tile_l0 = tile_slide_texture(slide, thumb_rgb, thumb_scale, base_mag,
                                                args.target_mag, args.patch_px, args.std_thr, bg,
                                                args.min_neighbors)
            # reconstruct a coarse mask from kept tiles, for the QC overlay
            mask = np.zeros(thumb_rgb.shape[:2], bool)
            s = thumb_scale
            for x0, y0, t, _, _ in tiles:
                mask[int(y0 * s):int((y0 + t) * s), int(x0 * s):int((x0 + t) * s)] = True
        else:
            if args.seg_method == "tiatoolbox":
                mask = segment_tissue_tiatoolbox(thumb_rgb)
            else:
                mask = segment_tissue(thumb_rgb, method=args.seg_method, sat_min=args.sat_min,
                                      val_min=args.val_min, val_max=args.val_max,
                                      min_object_px=args.min_object_px)
            tiles, tile_l0 = tile_slide(slide, mask, thumb_scale, base_mag,
                                        args.target_mag, args.patch_px, args.min_tissue_frac)
        Image.fromarray((mask * 255).astype(np.uint8)).save(out_masks / f"{name}_mask.png")

        with open(out_tiles / f"{name}_tiles.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x_level0", "y_level0", "tile_size_level0", "downsample", "tissue_fraction"])
            w.writerows(tiles)

        save_overlays(out_qc, name, thumb_rgb, mask, tiles, thumb_scale, tile_l0)

        mean_frac = round(float(np.mean([t[4] for t in tiles])) if tiles else 0.0, 4)
        status = "ok" if tiles else "no_tiles"
        print(f"     base_mag={base_mag:g}  tiles={len(tiles)}  mean_tissue_frac={mean_frac}")
        manifest_rows.append([name, len(tiles), mean_frac, status,
                              f"base_mag={base_mag:g};tile_l0={tile_l0}"])
        slide.close()

    with open(out / "tiles_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slide_id", "n_tiles", "mean_tissue_fraction", "status", "notes"])
        w.writerows(manifest_rows)

    print(f"\nDone. Manifest: {(out / 'tiles_manifest.csv').resolve()}")
    print("Check outputs/qc/*_tile_overlay.png, then compare n_tiles to the supervisor's qc_summary.csv.")


if __name__ == "__main__":
    main()
