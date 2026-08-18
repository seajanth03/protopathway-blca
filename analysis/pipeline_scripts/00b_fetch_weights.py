#!/usr/bin/env python3
"""
Fetch the U-Net weights directly via GitHub's Git-LFS Batch API.

Why: the file UNet_512_1.pth.tar is stored with Git LFS. Plain clone / browser
"Raw" only gives the 134-byte pointer. This script reads that pointer (oid + size),
asks GitHub's LFS server for the real download URL, and downloads the ~208 MB blob.
No git-lfs install, no browser needed. Works anonymously for public repos.

Run from the new_analysis_2026 folder:
    python scripts\\00b_fetch_weights.py
"""

import json
import sys
import urllib.request
from pathlib import Path

# The LFS object lives in the WSI_Segmentation repo (.gitattributes tracks *.pth.tar).
LFS_BATCH_URL = "https://github.com/AmayaGS/WSI_Segmentation.git/info/lfs/objects/batch"
POINTER = Path("external/UNet_512_1.pth.tar")          # the 134-byte pointer you placed
OUT = Path("external/UNet_512_1.pth.tar")              # overwrite with the real file
# Fallback oid/size (from the pointer we already inspected) in case parsing fails:
FALLBACK_OID = "06778f5a1e71158a55561167faaaa6999e88b28e70f3f7cde660d981540bbcb0"
FALLBACK_SIZE = 207814305


def read_pointer(path):
    oid, size = None, None
    try:
        for line in path.read_text().splitlines():
            if line.startswith("oid sha256:"):
                oid = line.split("sha256:")[1].strip()
            elif line.startswith("size "):
                size = int(line.split()[1])
    except Exception:
        pass
    return oid or FALLBACK_OID, size or FALLBACK_SIZE


def get_download_href(oid, size):
    body = json.dumps({
        "operation": "download",
        "transfers": ["basic"],
        "objects": [{"oid": oid, "size": size}],
    }).encode()
    req = urllib.request.Request(
        LFS_BATCH_URL, data=body,
        headers={
            "Accept": "application/vnd.git-lfs+json",
            "Content-Type": "application/vnd.git-lfs+json",
            "User-Agent": "git-lfs",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    obj = data["objects"][0]
    if "actions" not in obj or "download" not in obj["actions"]:
        raise RuntimeError(f"No download action returned: {json.dumps(obj)[:300]}")
    act = obj["actions"]["download"]
    return act["href"], act.get("header", {})


def download(href, headers, out, expected_size):
    req = urllib.request.Request(href, headers=headers or {})
    print(f"Downloading ~{expected_size/1e6:.0f} MB ...")
    with urllib.request.urlopen(req, timeout=120) as r, open(out, "wb") as f:
        done = 0
        while True:
            chunk = r.read(1 << 20)  # 1 MB
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            pct = 100 * done / expected_size if expected_size else 0
            print(f"\r  {done/1e6:7.1f} MB  ({pct:5.1f}%)", end="", flush=True)
    print()


def main():
    if not POINTER.exists():
        print(f"[warn] {POINTER} not found; using built-in oid/size.")
    oid, size = read_pointer(POINTER)
    print(f"oid={oid}\nsize={size}")
    try:
        href, headers = get_download_href(oid, size)
    except Exception as e:
        sys.exit(f"LFS batch request failed: {e}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    download(href, headers, OUT, size)
    actual = OUT.stat().st_size
    if actual < 1_000_000:
        sys.exit(f"[ERROR] downloaded only {actual} bytes; not the real file.")
    print(f"\nDone: {OUT.resolve()}  ({actual/1e6:.1f} MB)")
    print("Real weights in place. Tell me and I'll write the U-Net segmentation.")


if __name__ == "__main__":
    main()
