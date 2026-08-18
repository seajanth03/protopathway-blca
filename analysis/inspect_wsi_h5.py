"""
inspect_wsi_h5.py
=================

Pre-flight check for the Mahmood UNI2-h .h5 features BEFORE running
`main.py preprocess wsi`. Catches the two things that silently break that step:

  1. The HDF5 dataset key name. ProtoPathway's loader expects 'features'
     (falls back to 'feats', else the FIRST key). If a file stores features
     under another name and also has 'coords', the first-key fallback can grab
     the wrong array. This prints the real keys/shapes/dtypes so you know.

  2. Slide <-> label coverage. Reproduces the repo's DX filter and patient-ID
     parsing, then reports how many label patients have features and how many
     feature files have no matching label. Large gaps distort the cohort.

Run it on your extracted BLCA features dir + the labels CSV. Read-only, no writes.

Usage
-----
    python inspect_wsi_h5.py \
        --features-dir ./wsi_raw/TCGA-BLCA \
        --labels ./assets/cohorts/TCGA-BLCA/labels.csv \
        --id-col case_id

Defaults for --dx-filter and --id-expr mirror configs/preprocessing/preprocess_wsi.yaml.
If the report looks right, the real `preprocess wsi` run will too.
"""

import os
import csv
import glob
import argparse
from collections import defaultdict

import h5py


def extract_patient_id(filename, expr):
    return eval(expr)  # same mechanism the repo uses; expr is trusted/local


def main():
    p = argparse.ArgumentParser(description="Pre-flight inspect UNI2-h .h5 features.")
    p.add_argument("--features-dir", required=True, help="dir of per-slide .h5 files")
    p.add_argument("--labels", required=True, help="labels.csv with the patient-id column")
    p.add_argument("--id-col", default="case_id", help="patient-id column in labels.csv")
    p.add_argument("--dx-filter", default="DX",
                   help="substring required in filename (diagnostic slides); '' to disable")
    p.add_argument("--id-expr",
                   default="'-'.join(filename.replace('.h5','').split('-')[:3])",
                   help="filename -> patient id (matches preprocess_wsi.yaml default)")
    p.add_argument("--sample", type=int, default=1, help="how many h5 files to dump keys for")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.features_dir, "*.h5")) +
                   glob.glob(os.path.join(args.features_dir, "*.hdf5")))
    if not files:
        raise SystemExit(f"No .h5 files in {args.features_dir}")
    print(f"Found {len(files)} .h5 files in {args.features_dir}\n")

    # --- 1. key/shape/dtype of sample files ---
    print("=" * 60)
    print("HDF5 STRUCTURE (what the loader will read)")
    print("=" * 60)
    feature_key_ok = True
    for fp in files[:args.sample]:
        with h5py.File(fp, "r") as f:
            keys = list(f.keys())
            print(f"\n{os.path.basename(fp)}")
            for k in keys:
                obj = f[k]
                shape = getattr(obj, "shape", "?")
                dtype = getattr(obj, "dtype", "?")
                print(f"   key='{k}'  shape={shape}  dtype={dtype}")
            if "features" not in keys and "feats" not in keys:
                feature_key_ok = False
                print(f"   WARNING: no 'features'/'feats' key; loader will use first key "
                      f"'{keys[0]}' which may be wrong if 'coords' sorts first.")
            if "coords" not in keys:
                print("   NOTE: no 'coords' key; spatial overlays (visualize step 6) will be off, "
                      "training still works.")

    # --- 2. DX filter + patient-id parse + coverage ---
    print("\n" + "=" * 60)
    print("DX FILTER + PATIENT-ID PARSE + LABEL COVERAGE")
    print("=" * 60)
    patient_files = defaultdict(list)
    skipped = 0
    for fp in files:
        name = os.path.basename(fp)
        if args.dx_filter and args.dx_filter not in name:
            skipped += 1
            continue
        try:
            pid = extract_patient_id(name, args.id_expr)
            patient_files[pid].append(name)
        except Exception as e:
            print(f"   parse error on {name}: {e}")
            skipped += 1

    feat_patients = set(patient_files)
    multi = {p: n for p, n in ((p, len(v)) for p, v in patient_files.items()) if n > 1}
    print(f"Slides after DX filter: {len(files) - skipped} (skipped {skipped})")
    print(f"Unique feature patients: {len(feat_patients)}")
    print(f"Patients with >1 slide: {len(multi)} "
          f"(repo keeps the {2} largest by patch count)")
    print(f"Example IDs: {sorted(feat_patients)[:3]}")

    # labels
    label_patients = set()
    with open(args.labels, newline="") as fh:
        reader = csv.DictReader(fh)
        if args.id_col not in reader.fieldnames:
            raise SystemExit(f"Column '{args.id_col}' not in labels.csv. "
                             f"Columns: {reader.fieldnames}")
        for row in reader:
            label_patients.add(str(row[args.id_col]).strip())

    have = feat_patients & label_patients
    no_feat = label_patients - feat_patients   # label patients with no slide features
    no_label = feat_patients - label_patients  # slides with no label (dropped in training)
    print(f"\nLabel patients: {len(label_patients)}")
    print(f"  with features (usable): {len(have)}")
    print(f"  MISSING features: {len(no_feat)}  {sorted(no_feat)[:5]}")
    print(f"  feature files with NO label (dropped): {len(no_label)}  {sorted(no_label)[:5]}")

    print("\n" + "=" * 60)
    if not feature_key_ok:
        print("ACTION: confirm the feature key name; set the loader/key if it is not "
              "'features'/'feats'.")
    if len(have) == 0:
        print("ACTION: zero overlap. ID format mismatch between filenames and "
              f"'{args.id_col}'. Check --id-expr against the printed example IDs.")
    elif len(no_feat) > 0.1 * len(label_patients):
        print("ACTION: >10% of label patients lack features. Verify you downloaded the "
              "full cohort and the DX filter is correct.")
    else:
        print("OK: structure and coverage look sane. Proceed to `main.py preprocess wsi`.")
    print("=" * 60)


if __name__ == "__main__":
    main()
