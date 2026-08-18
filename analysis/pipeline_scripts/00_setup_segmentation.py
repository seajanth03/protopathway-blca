#!/usr/bin/env python3
"""
One-shot setup for the WSI_Segmentation U-Net.

Does everything from the command line:
  1. Clones the two AmayaGS repos (code + trained weights) into external/.
  2. Locates the trained U-Net weights (UNet_512_1.pth.tar), handling git-LFS
     and falling back to a direct download if needed.
  3. Loads the checkpoint and prints its structure (layer names + shapes) so we
     can wire up the model correctly in the next step.
  4. Writes a summary to external/segmentation_setup_report.txt.

Run from the new_analysis_2026 folder, with your venv active:
    python scripts\\00_setup_segmentation.py

Requires: git on PATH, torch installed (you already have both). git-lfs is used
automatically if the weights are stored as LFS; the script installs/pulls it.
"""

import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

EXTERNAL = Path("external")
REPOS = {
    "WSI_Segmentation": "https://github.com/AmayaGS/WSI_Segmentation.git",
    "IHC_Synovium_Segmentation": "https://github.com/AmayaGS/IHC_Synovium_Segmentation.git",
}
WEIGHT_NAME = "UNet_512_1.pth.tar"
# Direct-download fallbacks (try both default branch names).
RAW_URLS = [
    "https://raw.githubusercontent.com/AmayaGS/IHC_Synovium_Segmentation/main/UNet%20weights/UNet_512_1.pth.tar",
    "https://raw.githubusercontent.com/AmayaGS/IHC_Synovium_Segmentation/master/UNet%20weights/UNet_512_1.pth.tar",
    "https://github.com/AmayaGS/IHC_Synovium_Segmentation/raw/main/UNet%20weights/UNet_512_1.pth.tar",
    "https://github.com/AmayaGS/IHC_Synovium_Segmentation/raw/master/UNet%20weights/UNet_512_1.pth.tar",
]


def run(cmd, cwd=None):
    print(f"  $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def have(tool):
    return shutil.which(tool) is not None


def clone_repos():
    EXTERNAL.mkdir(exist_ok=True)
    if not have("git"):
        sys.exit("git is not installed or not on PATH. Install Git for Windows first: https://git-scm.com/download/win")
    for name, url in REPOS.items():
        dest = EXTERNAL / name
        if dest.exists():
            print(f"[skip] {name} already cloned at {dest}")
            continue
        print(f"[clone] {name}")
        r = run(["git", "clone", "--depth", "1", url, str(dest)])
        if r.returncode != 0:
            print(f"  [warn] clone failed:\n{r.stderr.strip()}")
        else:
            print(f"  ok -> {dest}")


def looks_like_lfs_pointer(path):
    try:
        if path.stat().st_size < 1024:
            head = path.read_bytes()[:200]
            return b"git-lfs" in head
    except OSError:
        pass
    return False


def find_weights():
    # 1) look inside the cloned repos
    for p in EXTERNAL.rglob(WEIGHT_NAME):
        if not looks_like_lfs_pointer(p):
            return p
        print(f"[lfs] {p} is an LFS pointer, attempting git lfs pull")
        repo = p
        while repo.parent != EXTERNAL and repo.parent != repo:
            repo = repo.parent
        if have("git"):
            run(["git", "lfs", "install"], cwd=str(repo))
            run(["git", "lfs", "pull"], cwd=str(repo))
        if not looks_like_lfs_pointer(p):
            return p
    return None


def direct_download():
    dest = EXTERNAL / WEIGHT_NAME
    for url in RAW_URLS:
        print(f"[download] trying {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 1024 and b"git-lfs" in data[:200]:
                print("  got an LFS pointer, not the real file; trying next URL")
                continue
            dest.write_bytes(data)
            print(f"  ok -> {dest} ({len(data)/1e6:.1f} MB)")
            return dest
        except Exception as e:
            print(f"  failed: {e}")
    return None


def inspect_checkpoint(path, report):
    import torch
    report.append(f"Weight file: {path}  ({path.stat().st_size/1e6:.1f} MB)")
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location="cpu")
    report.append(f"Top-level type: {type(ckpt)}")

    state = None
    if isinstance(ckpt, dict):
        report.append(f"Top-level keys: {list(ckpt.keys())}")
        for k in ("state_dict", "model_state_dict", "model", "net"):
            if k in ckpt and isinstance(ckpt[k], dict):
                state = ckpt[k]
                report.append(f"Using nested state dict under '{k}'")
                break
        if state is None and all(hasattr(v, "shape") for v in ckpt.values()):
            state = ckpt  # the dict IS the state_dict
            report.append("Top-level dict appears to be the state_dict itself")
    if state is None:
        report.append("Could not locate a tensor state_dict; full object printed above.")
        return

    items = [(k, tuple(v.shape)) for k, v in state.items() if hasattr(v, "shape")]
    n_params = sum(int(__import__("numpy").prod(s)) for _, s in items)
    report.append(f"Num tensors: {len(items)}  |  Total params: {n_params:,}")
    report.append("First layers (infer INPUT channels from the first conv weight [out,in,k,k]):")
    for k, s in items[:6]:
        report.append(f"   {k}  {s}")
    report.append("Last layers (infer OUTPUT channels from the final conv):")
    for k, s in items[-6:]:
        report.append(f"   {k}  {s}")


def main():
    report = ["=== Segmentation setup report ==="]
    print("\n--- Step 1/3: clone repos ---")
    clone_repos()

    print("\n--- Step 2/3: locate weights ---")
    w = find_weights()
    if w is None:
        print("Weights not found in clones; trying direct download.")
        w = direct_download()
    if w is None:
        report.append("WEIGHTS NOT OBTAINED. Check network / repo availability.")
        print("\n[ERROR] Could not obtain weights. See report.")
    else:
        report.append(f"Weights ready at: {w.resolve()}")

        print("\n--- Step 3/3: inspect checkpoint ---")
        try:
            inspect_checkpoint(w, report)
        except Exception as e:
            report.append(f"Inspection failed: {e}")
            print(f"[warn] inspection failed: {e}")

    out = EXTERNAL / "segmentation_setup_report.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(str(r) for r in report), encoding="utf-8")
    print("\n".join(str(r) for r in report))
    print(f"\nReport written to {out.resolve()}")
    print("Paste this report back and I'll write the U-Net segment_tissue() against it.")


if __name__ == "__main__":
    main()
