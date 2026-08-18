#!/usr/bin/env python3
"""
Baseline characteristics of the 359 TCGA-BLCA patients used in this study.

    python cohort_characteristics.py --out ../../../Results

Author: Seajanth

WHY THIS EXISTS
---------------
The dissertation reported endpoint counts and fold composition but never described the study
population. A reader cannot judge external validity without knowing the age distribution, the
sex ratio, how advanced the tumours were, or how long patients were followed. This script
builds a standard Table 1 for exactly the 359 patients defined by data_splits.pkl, so the
denominator matches every model in the study.

WHERE EACH VARIABLE COMES FROM
------------------------------
The clinical file shipped with the modelling code (data/raw_inputs/TCGA-BLCA.csv in this
repository) carries only age, sex, tissue source site and survival. Stage, grade and molecular
subtype are not in it, so they are pulled from public sources and cached next to this script:

  stage, T/N/M, race, neoadjuvant therapy   cBioPortal, blca_tcga_pan_can_atlas_2018
  histologic grade                          UCSC Xena, TCGA.BLCA.sampleMap/BLCA_clinicalMatrix
  expression for subtype calling            UCSC Xena, TCGA.BLCA.sampleMap/HiSeqV2
                                            log2(normalised count + 1), which is the scale the
                                            consensus classifier expects
  consensus class centroids                 consensusMIBC v1.1.0 (Kamoun et al., 2020),
                                            data/centroids.RData from the cit-bioinfo repository

Molecular subtype is assigned with the published consensusMIBC method itself: nearest centroid
by Pearson correlation over the 842 of 857 centroid genes present in the Xena matrix, unclassified
if the best correlation falls below 0.2. This replaces the signature-score approximation used
earlier in the project, which was never intended as a subtype call.

Survival counts are recomputed from the study's own labels.csv and the shipped censorship flags,
not taken from the external sources, so that Table 1 cannot silently disagree with the endpoint
table already in Methods.

Follow-up is reported two ways. Median observed time is the median of time to event or censoring
across everyone. Median follow-up is the reverse Kaplan-Meier estimate, which treats death as
censoring and censoring as the event, and is the quantity that actually describes how long the
cohort was watched.
"""

import argparse
import io
import json
import pickle
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parent / "cohort_cache"
LEV = ["LumP", "LumNS", "LumU", "Stroma-rich", "Ba/Sq", "NE-like"]

CBIO = "https://www.cbioportal.org/api/studies/blca_tcga_pan_can_atlas_2018/clinical-data/fetch"
XENA = "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.BLCA.sampleMap"
CENTROIDS = "https://raw.githubusercontent.com/cit-bioinfo/consensusMIBC/master/data/centroids.RData"

CBIO_ATTRS = [
    "AGE", "SEX", "RACE", "AJCC_PATHOLOGIC_TUMOR_STAGE",
    "PATH_T_STAGE", "PATH_N_STAGE", "PATH_M_STAGE",
    "HISTORY_NEOADJUVANT_TRTYN", "DAYS_LAST_FOLLOWUP",
]


def get(url, name, binary=True):
    """Download once, then reuse. Keeps the table reproducible offline."""
    CACHE.mkdir(exist_ok=True)
    p = CACHE / name
    if not p.exists():
        print(f"  downloading {name}")
        with urllib.request.urlopen(url, timeout=300) as r:
            p.write_bytes(r.read())
    return p


def post_json(url, payload, name):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / name
    if not p.exists():
        print(f"  downloading {name}")
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            p.write_bytes(r.read())
    return json.loads(p.read_text())


def gunzip(p):
    import gzip
    out = p.with_suffix("")
    if not out.exists():
        out.write_bytes(gzip.decompress(p.read_bytes()))
    return out


def consensus_class(ids):
    """consensusMIBC nearest-centroid classification, reimplemented from the package source."""
    import pyreadr
    cen = pyreadr.read_r(str(get(CENTROIDS, "centroids.RData")))["centroids"]
    expr = pd.read_csv(gunzip(get(f"{XENA}/HiSeqV2.gz", "HiSeqV2.gz")), sep="\t", index_col=0)
    expr = expr[[s for s in expr.columns if s.endswith("-01")]]      # primary tumours only
    expr.columns = [s[:12] for s in expr.columns]
    expr = expr.loc[:, ~expr.columns.duplicated()]

    genes = [g for g in cen["hgnc_symbol"] if g in expr.index]
    if len(genes) < 0.5 * len(cen):
        print("  WARNING: fewer than half the centroid genes are present", file=sys.stderr)
    C = cen.set_index("hgnc_symbol").loc[genes, LEV].astype(float)
    X = expr.loc[genes, [i for i in ids if i in expr.columns]]

    Xc, Cc = X - X.values.mean(0), C - C.values.mean(0)
    num = Xc.T.values @ Cc.values
    den = np.outer(np.sqrt((Xc.values ** 2).sum(0)), np.sqrt((Cc.values ** 2).sum(0)))
    cor = pd.DataFrame(num / den, index=X.columns, columns=LEV)

    best, top = cor.idxmax(axis=1), cor.max(axis=1)
    delta = top.values[:, None] - cor.values
    sep = np.sort(delta, axis=1)[:, 1] / np.median(delta, axis=1)

    out = pd.DataFrame({"consensus_class": best, "cor_to_nearest": top.round(4),
                        "separation_level": np.round(sep, 3), "n_genes_used": len(genes)})
    out.loc[top < 0.2, ["consensus_class", "separation_level"]] = np.nan
    return out


def reverse_km_median(time, event):
    """Median follow-up: Kaplan-Meier with the censoring indicator reversed."""
    t = np.asarray(time, float)
    cens = 1 - np.asarray(event, int)
    order = np.argsort(t)
    t, cens = t[order], cens[order]
    n, surv, prev = len(t), 1.0, 0.0
    for i, ti in enumerate(t):
        if cens[i]:
            surv *= 1 - 1 / (n - i)
        if surv <= 0.5:
            return float(ti)
        prev = ti
    return float(prev)


def fmt_n(n, total):
    return f"{n} ({100 * n / total:.1f})"


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--splits", default=str(root / "data/processed/data_splits.pkl"))
    ap.add_argument("--labels", default=str(root / "data/processed/labels.csv"))
    ap.add_argument("--clin", default=str(root / "data/raw_inputs/TCGA-BLCA.csv"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cv = pickle.load(open(args.splits, "rb"))["CV"]
    ids = sorted({p for f in cv for k in ("Train", "Val") for p in cv[f][k]})
    fold_of = {p: f for f in cv for p in cv[f]["Val"]}
    N = len(ids)
    print(f"cohort: {N} patients")

    local = pd.read_csv(args.clin).drop_duplicates("case_id").set_index("case_id").loc[ids]
    lab = pd.read_csv(args.labels).set_index("case_id").loc[ids]

    print("clinical sources")
    recs = post_json(f"{CBIO}?clinicalDataType=PATIENT&projection=DETAILED",
                     {"attributeIds": CBIO_ATTRS, "ids": ids}, "cbioportal_patient.json")
    cb = (pd.DataFrame([{"case_id": r["patientId"], "a": r["clinicalAttributeId"], "v": r["value"]}
                        for r in recs])
          .pivot(index="case_id", columns="a", values="v").reindex(ids))

    xn = pd.read_csv(get(f"{XENA}/BLCA_clinicalMatrix", "BLCA_clinicalMatrix"),
                     sep="\t", low_memory=False)
    xn["case_id"] = xn.sampleID.str[:12]
    xn = xn.drop_duplicates("case_id").set_index("case_id").reindex(ids)

    print("consensus subtype")
    sub = consensus_class(ids).reindex(ids)

    # ---------------------------------------------------------------- assemble
    age = local["age"].astype(float)
    ev = {"OS": lab["event"].astype(int).values,
          "DSS": (1 - local["censorship_dss"].astype(int)).values,
          "PFI": (1 - local["censorship_pfi"].astype(int)).values}
    tm = {"OS": local["survival_months"].astype(float).values,
          "DSS": local["survival_months_dss"].astype(float).values,
          "PFI": local["survival_months_pfi"].astype(float).values}

    rows = []
    add = lambda g, v, s: rows.append({"group": g, "variable": v, "summary": s})

    add("Patients", "Total analysed", str(N))

    add("Age at diagnosis (years)", "Median (IQR)",
        f"{age.median():.0f} ({age.quantile(.25):.0f} to {age.quantile(.75):.0f})")
    add("Age at diagnosis (years)", "Range", f"{age.min():.0f} to {age.max():.0f}")

    sx = local["is_female"].astype(int)
    add("Sex", "Male", fmt_n(int((sx == 0).sum()), N))
    add("Sex", "Female", fmt_n(int((sx == 1).sum()), N))

    st = cb["AJCC_PATHOLOGIC_TUMOR_STAGE"].str.upper().str.replace("STAGE ", "", regex=False).str.strip()
    for lv in ["I", "II", "III", "IV"]:
        add("Pathologic stage", f"Stage {lv}", fmt_n(int((st == lv).sum()), N))
    add("Pathologic stage", "Not reported", fmt_n(int(st.isna().sum()), N))

    # Substages are collapsed and node status is grouped. The uncollapsed values stay in the
    # per-patient file; a Table 1 with eleven T categories is not a summary of anything.
    t = cb["PATH_T_STAGE"].str.upper().str.replace(r"^(T\d)[AB]$", r"\1", regex=True)
    for lv in ["T0", "T1", "T2", "T3", "T4", "TX"]:
        n = int((t == lv).sum())
        if n:
            add("Pathologic T category", lv, fmt_n(n, N))
    if t.isna().sum():
        add("Pathologic T category", "Not reported", fmt_n(int(t.isna().sum()), N))

    n_ = cb["PATH_N_STAGE"].str.upper()
    add("Pathologic N category", "N0", fmt_n(int((n_ == "N0").sum()), N))
    add("Pathologic N category", "N1 to N3",
        fmt_n(int(n_.isin(["N1", "N2", "N3"]).sum()), N))
    add("Pathologic N category", "NX or not reported",
        fmt_n(int((n_ == "NX").sum() + n_.isna().sum()), N))

    gr = xn["neoplasm_histologic_grade"]
    for lv, label in [("High Grade", "High grade"), ("Low Grade", "Low grade")]:
        add("Histologic grade", label, fmt_n(int((gr == lv).sum()), N))
    add("Histologic grade", "Not reported", fmt_n(int(gr.isna().sum()), N))

    cc = sub["consensus_class"]
    for lv in LEV:
        add("Consensus molecular class", lv, fmt_n(int((cc == lv).sum()), N))
    if cc.isna().sum():
        add("Consensus molecular class", "Unclassified", fmt_n(int(cc.isna().sum()), N))

    nt = cb["HISTORY_NEOADJUVANT_TRTYN"]
    add("Neoadjuvant therapy", "Yes", fmt_n(int((nt == "Yes").sum()), N))
    add("Neoadjuvant therapy", "No", fmt_n(int((nt == "No").sum()), N))

    rc = cb["RACE"].str.title()          # per-patient file only, not the summary table

    for ep in ["OS", "DSS", "PFI"]:
        add("Endpoints", f"{ep} events", fmt_n(int(ev[ep].sum()), N))
    add("Endpoints", "OS median observed time (months)", f"{np.median(tm['OS']):.1f}")
    add("Endpoints", "Median follow-up, reverse KM (months)",
        f"{reverse_km_median(tm['OS'], ev['OS']):.1f}")
    cen = tm["OS"][ev["OS"] == 0]
    add("Endpoints", "Follow-up among survivors, median (IQR) months",
        f"{np.median(cen):.1f} ({np.percentile(cen, 25):.1f} to {np.percentile(cen, 75):.1f})")

    site = local["site"].astype(str)
    vc = site.value_counts()
    add("Tissue source sites", "Distinct sites", str(site.nunique()))
    add("Tissue source sites", "Patients per site, median (range)",
        f"{int(vc.median())} ({vc.min()} to {vc.max()})")
    add("Tissue source sites", "Largest site, n (%)", f"{vc.index[0]}, {fmt_n(int(vc.iloc[0]), N)}")
    add("Tissue source sites", "Sites contributing fewer than 5 patients",
        f"{int((vc < 5).sum())} sites, {int(vc[vc < 5].sum())} patients")

    tab = pd.DataFrame(rows)
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "tables" / "T0_cohort_characteristics.csv", index=False)

    # per-patient file so the table can be audited and reused
    per = pd.DataFrame({
        "case_id": ids, "fold": [fold_of[i] for i in ids], "site": site.values,
        "age": age.values, "sex": np.where(sx == 1, "Female", "Male"),
        "stage": st.values, "t_stage": cb["PATH_T_STAGE"].values,
        "n_stage": cb["PATH_N_STAGE"].values, "m_stage": cb["PATH_M_STAGE"].values,
        "grade": gr.values, "race": rc.values, "neoadjuvant": nt.values,
        "consensus_class": cc.values, "separation_level": sub["separation_level"].values,
        "os_months": tm["OS"], "os_event": ev["OS"],
        "dss_months": tm["DSS"], "dss_event": ev["DSS"],
        "pfi_months": tm["PFI"], "pfi_event": ev["PFI"],
    })
    per.to_csv(out / "tables" / "T0b_cohort_per_patient.csv", index=False)

    # fold-wise version, to show the folds are comparable on the baseline variables
    fr = []
    for f in sorted(per.fold.unique()):
        s = per[per.fold == f]
        fr.append({
            "fold": f, "n": len(s),
            "age_median": round(s.age.median(), 1),
            "female_pct": round(100 * (s.sex == "Female").mean(), 1),
            "stage_III_IV_pct": round(100 * s.stage.isin(["III", "IV"]).mean(), 1),
            "high_grade_pct": round(100 * (s.grade == "High Grade").mean(), 1),
            "basq_pct": round(100 * (s.consensus_class == "Ba/Sq").mean(), 1),
            "lump_pct": round(100 * (s.consensus_class == "LumP").mean(), 1),
            "os_event_rate": round(s.os_event.mean(), 3),
            "median_os_months": round(s.os_months.median(), 1),
            "n_sites": s.site.nunique(),
        })
    pd.DataFrame(fr).to_csv(out / "tables" / "T0c_cohort_by_fold.csv", index=False)

    print(tab.to_string(index=False))
    print(f"\nwrote {out / 'tables' / 'T0_cohort_characteristics.csv'}")
    print(f"wrote {out / 'tables' / 'T0b_cohort_per_patient.csv'}")
    print(f"wrote {out / 'tables' / 'T0c_cohort_by_fold.csv'}")


if __name__ == "__main__":
    main()
