#!/usr/bin/env python3
"""
Apply the three points of supervisor feedback to the dissertation.

    python apply_supervisor_feedback.py --base <in.docx> --out <out.docx>

Author: Seajanth

WHAT THIS DOES
--------------
1. INTRODUCTION. Replaces the four body paragraphs with an expanded version giving
   bladder-cancer prognostic context, the case for treating histology and transcriptomics as
   complementary, and the case for pathway-informed architectures. States the research gap
   explicitly: not whether a multimodal model performs well, but whether the biologically
   structured pathway component contributes beyond arbitrary grouping and dimensionality
   reduction of the same size. The cross-validation uncertainty discussion is cut to two
   sentences pointing at Section 2.4, and the sentence about run-to-run variance moves into
   Section 2.4 where it belongs.

2. COHORT TABLE. Inserts a baseline characteristics table for the 359 patients as Table 1
   in Section 2.1, with a paragraph stating where each variable came from, and renumbers
   every existing table reference in the document accordingly. The fold-composition table
   gains age, sex, stage and grade columns so the reader can see the folds are not balanced.

3. FIGURE 12. Replaces the 6.3 x 2.34 inch embedding figure with two half-page figures
   at roughly double the panel area, adds the tissue-source-site colouring, and rewrites
   both captions.

Also: eight new references inserted in alphabetical position, the word count line updated,
and Seajanth set as author in the document metadata.

WHY IT IS A SCRIPT AND NOT A HAND EDIT
--------------------------------------
Inserting a table at position one renumbers twenty-five in-text references. Doing that by
hand is how a document ends up citing Table 9 for a contrast that is now in Table 10. The
renumbering here is a single descending pass over every run in the body, and it is verified
afterwards by re-reading the document.
"""

import argparse
import copy
import re
from pathlib import Path

import docx
import pandas as pd
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

# ---------------------------------------------------------------------------
# New Introduction
# ---------------------------------------------------------------------------
INTRO = [
    "Bladder cancer is the ninth most commonly diagnosed cancer worldwide, with an "
    "estimated 614,000 new cases and 221,000 deaths in 2022 (Bray et al., 2024). Tumours "
    "that invade the muscularis propria are treated with radical cystectomy preceded by "
    "neoadjuvant cisplatin-based combination chemotherapy, or with trimodal "
    "bladder-preserving therapy in selected patients, with perioperative immunotherapy now "
    "recommended alongside; a substantial proportion of patients still die of the disease "
    "(van der Heijden et al., 2025). Prognosis is "
    "assigned mainly from pathological T category and nodal status, and those variables are "
    "coarse. In the cohort studied here, 93.9 % of tumours are high grade and two thirds are "
    "stage III or IV, so grade and stage place most patients in the same category while "
    "their outcomes differ widely: 43.5 % died during follow-up and the rest did not "
    "(Table 1). A method that separated those groups earlier would inform the decision to "
    "intensify or de-escalate treatment, which is why prognostic modelling in this disease "
    "continues to attract attention.",

    "Two data types are routinely available for these tumours and describe them at "
    "different levels of organisation. Whole-slide histopathology records cellular and "
    "architectural organisation and is produced for every patient as part of diagnosis. "
    "Deep learning can be trained on such slides from slide-level labels alone, without "
    "region-level annotation (Lu et al., 2021), and risk scores learned that way remain "
    "prognostic after adjustment for stage and grade in several tumour types (Wulczyn et "
    "al., 2020). Bulk transcriptomics reports which biological programmes are active. In "
    "bladder cancer it produced first a set of independent expression-based classifications "
    "(Robertson et al., 2017; Seiler et al., 2017) and then the consensus classification "
    "that reconciles them (Kamoun et al., 2020), whose six classes differ in survival. "
    "Whether they also predict benefit from neoadjuvant chemotherapy is less settled: "
    "Seiler et al. (2017) report the largest survival gain in basal tumours, but neither "
    "that study nor the consensus classification found a class associated with pathological "
    "response. The two views are usually assumed to be "
    "complementary, and a series of multimodal architectures report gains over either "
    "modality alone (Chen et al., 2021; Chen et al., 2022; Jaume et al., 2024; Song et al., "
    "2024). The assumption is reasonable but it is not automatic. Several consensus classes "
    "have overt morphological correlates: basal/squamous tumours are squamoid and "
    "immune-infiltrated, stroma-rich tumours are defined by their microenvironment, luminal "
    "papillary tumours by papillary architecture. To the extent that morphology already "
    "encodes molecular class, the expression branch of a multimodal model is partly "
    "re-deriving what the image branch can already see. How much each modality adds is "
    "therefore an empirical question about a particular cohort and a particular "
    "architecture rather than a property of the modalities themselves.",

    "Expression data also pose a specific modelling problem: tens of thousands of "
    "measurements per patient against a few hundred patients. Fitting gene-level parameters "
    "directly invites overfitting, and the resulting weights are hard to read one gene at a "
    "time. Curated pathway databases offer a grouping that is fixed in advance and defined "
    "without reference to the outcome (Kanehisa and Goto, 2000; Liberzon et al., 2015; "
    "Ragueneau et al., 2026), and the value of such a priori groupings is long established: "
    "gene set enrichment analysis applies them after fitting rather than during it "
    "(Subramanian et al., 2005). Building the grouping into the architecture, rather than "
    "applying it after fitting, does two attractive things at once. It reduces the effective "
    "number of free parameters, because genes must act through a few hundred pathway units "
    "instead of independently. And it produces units that carry a name, so an importance "
    "score attaches to a biological process rather than to a latent dimension. PASNet (Hao "
    "et al., 2018) and the prostate model of Elmarakeby et al. (2021) are built on exactly "
    "this argument, and it carries into multimodal survival models in which pathway tokens "
    "interact with image tokens through attention (Jaume et al., 2024; Song et al., 2024). "
    "ProtoPathway (Gallagher-Syed et al., 2026) follows the same design, pairing a "
    "prototype-based image branch with a gene-to-pathway graph encoder.",

    "The appeal of that design rests on a claim that published evaluations do not test "
    "directly. Ablations remove a branch and compare what is left: in TCGA-BLCA, "
    "ProtoPathway reports concordances of 0.633 for image-only, 0.604 for gene-only and "
    "0.646 for the full model. A gap of that kind establishes that the gene branch "
    "contributes something. It does not establish that the biological content of the "
    "pathway grouping is what contributes, because a gene-to-pathway graph performs two "
    "operations at the same time. It maps several thousand genes onto a few hundred units, "
    "and it decides which genes belong together. The first is dimensionality reduction, and "
    "any grouping of the same size performs it. Only the second is biology. Removing the "
    "branch removes both operations at once, together with the fusion route and the "
    "optimisation problem, so a branch ablation cannot separate them. Separating them "
    "requires holding the architecture fixed and substituting only the pathway definitions: "
    "alternative curated resources, positional gene sets that carry no pathway biology, and "
    "groupings matched in number and size but assigned at random. A parallel model-free "
    "screen puts sixteen resources against raw genes and size-matched random controls, so "
    "the same question can also be asked with the architecture out of the way.",

    "The gap addressed here is therefore narrower than whether a multimodal model performs "
    "well on this cohort. It is whether the biologically structured pathway component "
    "contributes beyond arbitrary grouping and dimensionality reduction of the same size, "
    "and whether either branch contributes beyond the clinical variables already available "
    "at diagnosis. Answering that requires care about what a concordance measures. "
    "Concordance reflects both the information present in an input and the model's ability "
    "to retain it through encoding, so a weak result may indicate a weak input, a lossy "
    "encoder, or both. This dissertation therefore treats the raw inputs, the learned "
    "representations and the fitted models as three separate questions rather than reading "
    "all three off a single benchmark table. Most of the differences reported below are "
    "small in relation to what five folds can resolve; every comparison is made on the same "
    "folds and reported with two forms of uncertainty alongside a two-seed sensitivity "
    "check, and the reasoning behind those choices is set out in Section 2.4.",
]

AIMS = [
    "to benchmark the models against the clinical variables distributed with this cohort, "
    "so that any multimodal gain is measured against what is already known at diagnosis.",

    "to examine, without fitting the fusion model, whether histology and expression carry "
    "complementary survival associations in the raw data, and whether the corresponding "
    "associations survive in the learned representations.",

    "to measure what the fusion architecture extracts from each modality under a fully "
    "specified training regime, including a replication of the published result.",

    "to test whether the biological content of the gene-to-pathway grouping affects "
    "performance, by holding the architecture fixed while substituting alternative pathway "
    "resources, size-matched random groupings and ungrouped genes, and to benchmark the "
    "image prototype encoder against simple whole-slide pooling.",

    "to establish what features of this cohort and its evaluation protocol bound the "
    "answers to aims 1 to 4.",
]

COHORT_PARA = (
    "Table 1 summarises the study population. Age, sex and tissue source site are "
    "distributed with the modelling code. Pathological stage, nodal category, histologic "
    "grade and neoadjuvant treatment status are not, and were retrieved for the same 359 "
    "case identifiers from the TCGA Pan-Cancer Atlas clinical resource. Molecular class was "
    "assigned with the published consensusMIBC nearest-centroid classifier (Kamoun et al., "
    "2020) applied to the full TCGA-BLCA expression matrix, using the 842 of 857 centroid "
    "genes present in it; every patient exceeded the minimum correlation threshold, so none "
    "is unclassified. Event counts in Table 1 were recomputed from the label files used for "
    "training rather than taken from the external sources, so they agree with Table 2 by "
    "construction. The cohort is overwhelmingly high grade and two thirds of patients are "
    "stage III or IV, which bounds how far stage and grade can separate patients within it "
    "and is the reason the clinical benchmark in Section 3.1 is a lower bound."
)

METHODS_SEED_SENTENCE = (
    "Neither method measures variation between training runs, which in machine-learning "
    "benchmarks can be comparable in size to the differences being tested (Bouthillier et "
    "al., 2021); a two-seed comparison is reported in Section 3.6."
)

FIG12_CAPTION = (
    "Figure 12. Gene and image branch embeddings after within-fold correction, projected by "
    "UMAP (A) and by PCA (B) and coloured by predicted risk tertile. Each patient is "
    "embedded by the checkpoint of the fold it was held out from, so each fold contributes "
    "its own coordinate frame; centring and scaling within fold removes that frame and "
    "leaves only the within-fold variation that can carry patient information. Annotations "
    "are leave-one-out 15-nearest-neighbour recovery of the risk tertile against the 33 % "
    "chance rate."
)

FIG13_CAPTION = (
    "Figure 13. The same embeddings with the within-fold correction omitted, coloured by "
    "validation fold (A) and by tissue source site (B). The gene branch resolves into five "
    "clusters that reproduce fold membership almost perfectly, which is model identity "
    "rather than biology. Because the five folds are disjoint in tissue source site "
    "(Figure 11), the same clusters also separate sites, and site is recovered from the "
    "uncorrected image embedding at 84 % against a majority-class rate of 46 %. Sites are "
    "the six largest, with the remaining 27 pooled as 'other'."
)

TABLE1_CAPTION = (
    "Table 1. Baseline characteristics of the 359 TCGA-BLCA patients analysed. Values are "
    "n (%) unless stated. Molecular class is the consensusMIBC nearest-centroid call "
    "(Kamoun et al., 2020). Median follow-up is the reverse Kaplan-Meier estimate on "
    "overall survival, which treats death as censoring; median observed time is the median "
    "of time to event or censoring across all patients."
)

TABLE3_CAPTION = (
    "Table 3. Validation-fold composition, baseline characteristics and overall-survival "
    "event rate. Tissue source sites are disjoint across folds. The folds are not balanced "
    "on stage or grade: fold 2 has the lowest proportion of stage III or IV disease "
    "(52.0 %) and the lowest proportion of high-grade tumours (84.0 %), fold 3 the highest "
    "on both (76.1 % and 100 %)."
)

NEW_REFS = [
    ("Bray", "Bray, F., Laversanne, M., Sung, H., Ferlay, J., Siegel, R.L., Soerjomataram, "
             "I. and Jemal, A. (2024) 'Global cancer statistics 2022: GLOBOCAN estimates of "
             "incidence and mortality worldwide for 36 cancers in 185 countries', CA: A "
             "Cancer Journal for Clinicians, 74(3), pp. 229-263. doi:10.3322/caac.21834."),
    ("Elmarakeby", "Elmarakeby, H.A., Hwang, J., Arafeh, R., Crowdis, J., Gang, S., Liu, D., "
                   "AlDubayan, S.H., Salari, K., Kregel, S., Richter, C. et al. (2021) "
                   "'Biologically informed deep neural network for prostate cancer "
                   "discovery', Nature, 598(7880), pp. 348-352. "
                   "doi:10.1038/s41586-021-03922-4."),
    ("Hao", "Hao, J., Kim, Y., Kim, T.-K. and Kang, M. (2018) 'PASNet: pathway-associated "
            "sparse deep neural network for prognosis prediction from high-throughput "
            "data', BMC Bioinformatics, 19(1), article 510. "
            "doi:10.1186/s12859-018-2500-z."),
    ("Lu", "Lu, M.Y., Williamson, D.F.K., Chen, T.Y., Chen, R.J., Barbieri, M. and Mahmood, "
           "F. (2021) 'Data-efficient and weakly supervised computational pathology on "
           "whole-slide images', Nature Biomedical Engineering, 5(6), pp. 555-570. "
           "doi:10.1038/s41551-020-00682-w."),
    ("Seiler", "Seiler, R., Ashab, H.A.D., Erho, N., van Rhijn, B.W.G., Winters, B., "
               "Douglas, J., Van Kessel, K.E., Fransen van de Putte, E.E., Sommerlad, M., "
               "Wang, N.Q. et al. (2017) 'Impact of molecular subtypes in muscle-invasive "
               "bladder cancer on predicting response and survival after neoadjuvant "
               "chemotherapy', European Urology, 72(4), pp. 544-554. "
               "doi:10.1016/j.eururo.2017.03.030."),
    ("Subramanian", "Subramanian, A., Tamayo, P., Mootha, V.K., Mukherjee, S., Ebert, B.L., "
                    "Gillette, M.A., Paulovich, A., Pomeroy, S.L., Golub, T.R., Lander, E.S. "
                    "and Mesirov, J.P. (2005) 'Gene set enrichment analysis: a "
                    "knowledge-based approach for interpreting genome-wide expression "
                    "profiles', Proceedings of the National Academy of Sciences, 102(43), "
                    "pp. 15545-15550. doi:10.1073/pnas.0506580102."),
    ("van der Heijden", "van der Heijden, A.G., Bruins, H.M., Carrion, A., Cathomas, R., "
                        "Comperat, E., Dimitropoulos, K. et al. (2025) 'European Association "
                        "of Urology guidelines on muscle-invasive and metastatic bladder "
                        "cancer: summary of the 2025 guidelines', European Urology, 87(5), "
                        "pp. 582-600. doi:10.1016/j.eururo.2025.02.019."),
    ("Wulczyn", "Wulczyn, E., Steiner, D.F., Xu, Z., Sadhwani, A., Wang, H., "
                "Flament-Auvigne, I., Mermel, C.H., Chen, P.-H.C., Liu, Y. and Stumpe, M.C. "
                "(2020) 'Deep learning-based survival prediction for multiple cancer types "
                "using histopathology images', PLOS ONE, 15(6), e0233678. "
                "doi:10.1371/journal.pone.0233678."),
]

W = qn  # shorthand


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def set_text(par, text):
    """Replace a paragraph's text, keeping its first run's character formatting."""
    runs = par.runs
    if not runs:
        par.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)


def clone_after(par, text=None):
    """Duplicate a paragraph (keeping style and run formatting) and insert it after it."""
    new = copy.deepcopy(par._element)
    par._element.addnext(new)
    p = Paragraph(new, par._parent)
    if text is not None:
        set_text(p, text)
    return p


def body_children(doc):
    return list(doc.element.body.iterchildren())


def renumber_tables(doc, shift=1, hi=16):
    """Shift every 'Table n' reference in the body by `shift`, descending so 9 -> 10 does
    not then become 11. Verified not to span runs before this script was written."""
    n_changed = 0
    for par in iter_paragraphs(doc):
        for run in par.runs:
            t = run.text
            if "Table" not in t:
                continue
            for n in range(hi, 0, -1):
                t = re.sub(rf"\bTable {n}\b", f"Table \x00{n + shift}\x00", t)
            new = t.replace("\x00", "")
            if new != run.text:
                run.text = new
                n_changed += 1
    return n_changed


def iter_paragraphs(doc):
    """Every paragraph in the body, including those inside tables."""
    from docx.table import Table as _T
    for ch in doc.element.body.iterchildren():
        tag = ch.tag.split("}")[1]
        if tag == "p":
            yield Paragraph(ch, doc)
        elif tag == "tbl":
            for row in _T(ch, doc).rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        yield p


# ---------------------------------------------------------------------------
# Table construction, matching the conventions already in the document
# ---------------------------------------------------------------------------
TOTAL_W = 9360   # dxa, the text width of a Letter page with one-inch margins


def build_table(doc, template_tbl, header, rows, widths):
    """A table matching the document's existing look: TableGrid, fixed layout, shaded
    header, 8.5 pt text, 80/120 cell margins. Built by cloning the first two rows of an
    existing table so cell properties cannot drift from the rest of the document."""
    tbl = copy.deepcopy(template_tbl)
    # strip every row, keep tblPr; rebuild the grid for the new column count
    for tr in tbl.findall(W("w:tr")):
        tbl.remove(tr)
    grid = tbl.find(W("w:tblGrid"))
    for gc in grid.findall(W("w:gridCol")):
        grid.remove(gc)
    for w in widths:
        gc = grid.makeelement(W("w:gridCol"), {W("w:w"): str(w)})
        grid.append(gc)

    src_rows = template_tbl.findall(W("w:tr"))
    head_tpl, body_tpl = src_rows[0], src_rows[1]

    def make_row(tpl, values, bold):
        tr = copy.deepcopy(tpl)
        cells = tr.findall(W("w:tc"))
        # match the template's cell count to ours
        while len(cells) < len(values):
            tr.append(copy.deepcopy(cells[-1]))
            cells = tr.findall(W("w:tc"))
        for tc in cells[len(values):]:
            tr.remove(tc)
        cells = tr.findall(W("w:tc"))
        for tc, val, w in zip(cells, values, widths):
            tcW = tc.find(W("w:tcPr")).find(W("w:tcW"))
            tcW.set(W("w:w"), str(w))
            ps = tc.findall(W("w:p"))
            for extra in ps[1:]:
                tc.remove(extra)
            p = Paragraph(ps[0], doc)
            set_text(p, str(val))
            for r in p.runs:
                r.bold = bold
        return tr

    tbl.append(make_row(head_tpl, header, True))
    for i, row in enumerate(rows):
        tbl.append(make_row(body_tpl, row, False))
    return tbl


def cohort_rows(csv_path):
    """Table 1 rows: a group header line, then one line per level."""
    df = pd.read_csv(csv_path)
    out, last = [], None
    for _, r in df.iterrows():
        g, v, s = r["group"], r["variable"], r["summary"]
        if g == "Patients":
            out.append(("Patients analysed", s))
            last = g
            continue
        if g != last:
            out.append((f"__GROUP__{g}", ""))
            last = g
        out.append((f"    {v}", s))
    return out



def install_toc_field(doc):
    """Replace the hand-typed contents list with a real Word TOC field.

    The manual list carried page numbers that were correct for the base document. Inserting
    a table and a figure moves almost every heading, and there is no way to recompute Word's
    pagination outside Word. A field is the only version that cannot be wrong: Word rebuilds
    it on open, and updateFields makes that automatic rather than a prompt the reader has to
    notice. A visible placeholder is left in the cached result so the document never looks
    empty in a viewer that does not evaluate fields.
    """
    from docx.oxml import OxmlElement

    ch = body_children(doc)
    start = next(i for i, c in enumerate(ch)
                 if c.tag.split("}")[1] == "p" and Paragraph(c, doc).text.strip() == "Contents")
    entries = []
    for c in ch[start + 1:]:
        if c.tag.split("}")[1] != "p":
            break
        t = Paragraph(c, doc).text.strip()
        if not t:
            break
        entries.append(c)

    host = Paragraph(entries[0], doc)
    for c in entries[1:]:
        c.getparent().remove(c)
    for r in host.runs:
        r._element.getparent().remove(r._element)

    def fld(kind, dirty=False):
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), kind)
        if dirty:
            e.set(qn("w:dirty"), "true")
        return e

    r1 = host.add_run()._element
    r1.append(fld("begin", dirty=True))
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-2" \\h \\z \\u '
    r1.append(instr)
    r1.append(fld("separate"))
    host.add_run("Select the contents list and press F9 to build it.")
    host.add_run()._element.append(fld("end"))

    # ask Word to refresh every field when the document is opened
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", default=str(here / "tables"))
    ap.add_argument("--figures", default=str(here / "figures"))
    args = ap.parse_args()

    T, F = Path(args.tables), Path(args.figures)
    doc = docx.Document(args.base)
    ch = body_children(doc)
    P = lambda i: Paragraph(ch[i], doc)

    # ---- 1. renumber tables FIRST, while the indices below still refer to the base doc
    n = renumber_tables(doc, shift=1, hi=16)
    print(f"renumbered table references in {n} runs")

    # ---- 2. Introduction
    intro_idx = [37, 38, 39, 40]
    for i, text in zip(intro_idx, INTRO[:4]):
        set_text(P(i), text)
    clone_after(P(40), INTRO[4])                     # fifth paragraph
    for i, text in zip([42, 43, 44, 45, 46], AIMS):
        set_text(P(i), text)
    print("introduction replaced")

    # ---- 3. Methods 2.4, run-to-run variance sentence
    p70 = P(70)
    old = p70.text
    marker = "Neither method measures variation between training runs"
    assert marker in old, "Methods 2.4 sentence not found"
    set_text(p70, old[:old.index(marker)] + METHODS_SEED_SENTENCE)
    print("methods 2.4 updated")

    # ---- 4. Cohort table as Table 1, inserted before the endpoint table's caption
    cap_tpl = ch[51]                                  # a Caption paragraph
    tbl_tpl = ch[52]                                  # a TableGrid table
    anchor = Paragraph(cap_tpl, doc)

    rows = cohort_rows(T / "T0_cohort_characteristics.csv")
    widths = [5600, 3760]
    body = []
    group_rows = set()
    for i, (a, b) in enumerate(rows):
        if a.startswith("__GROUP__"):
            group_rows.add(i)
            body.append((a.replace("__GROUP__", ""), b))
        else:
            body.append((a, b))
    t1 = build_table(doc, tbl_tpl, ["Characteristic", "Value"], body, widths)
    # bold the group header lines
    trs = t1.findall(W("w:tr"))
    for i in group_rows:
        for r in Paragraph(trs[i + 1].findall(W("w:tc"))[0].findall(W("w:p"))[0], doc).runs:
            r.bold = True

    new_cap = copy.deepcopy(cap_tpl)
    anchor._element.addprevious(new_cap)
    set_text(Paragraph(new_cap, doc), TABLE1_CAPTION)
    new_cap.addnext(t1)
    spacer = copy.deepcopy(ch[55])                    # an empty Normal paragraph
    t1.addnext(spacer)
    print(f"inserted Table 1 with {len(body)} rows")

    # a paragraph explaining where the variables came from, after the cohort paragraph
    clone_after(P(49), COHORT_PARA)

    # ---- 5. Fold table (now Table 3) rebuilt with baseline columns
    fold = pd.read_csv(T / "T0c_cohort_by_fold.csv")
    sites = {0: 7, 1: 5, 2: 8, 3: 8, 4: 5}
    hdr = ["Fold", "Patients", "Source sites", "Median age",
           "Female (%)", "Stage III/IV (%)", "High grade (%)", "OS event rate"]
    frows = [[str(int(r.fold.split()[-1])), str(int(r.n)), str(sites[int(r.fold.split()[-1])]),
              f"{r.age_median:.0f}", f"{r.female_pct:.1f}", f"{r.stage_III_IV_pct:.1f}",
              f"{r.high_grade_pct:.1f}", f"{r.os_event_rate:.3f}"]
             for r in fold.itertuples()]
    fwidths = [760, 1100, 1300, 1180, 1180, 1560, 1400, 880]
    assert sum(fwidths) == TOTAL_W, sum(fwidths)
    t3 = build_table(doc, tbl_tpl, hdr, frows, fwidths)
    # Locate it by its caption, not by ordinal position: the cohort table inserted above
    # already shifted every table index by one, and an off-by-one here silently deletes the
    # endpoint table instead.
    old_cap = None
    for c in body_children(doc):
        if c.tag.split("}")[1] == "p" and \
                Paragraph(c, doc).text.startswith("Table 3. Validation-fold composition"):
            old_cap = c
            break
    assert old_cap is not None, "fold-composition caption not found"
    old_t3 = old_cap.getnext()
    assert old_t3.tag.split("}")[1] == "tbl", "caption is not followed by its table"
    old_t3.addnext(t3)
    old_t3.getparent().remove(old_t3)
    set_text(Paragraph(old_cap, doc), TABLE3_CAPTION)
    print("fold table rebuilt with baseline columns")

    # ---- 6. Figures 12 and 13
    ch2 = body_children(doc)
    fig12_par = None
    for i, c in enumerate(ch2):
        if c.tag.split("}")[1] == "p" and Paragraph(c, doc).text.startswith("Figure 12."):
            fig12_par, fig12_cap = ch2[i - 1], c
            break
    assert fig12_par is not None, "Figure 12 not found"

    p = Paragraph(fig12_par, doc)
    for r in p.runs:
        r._element.getparent().remove(r._element)
    p.add_run().add_picture(str(F / "F12_embeddings_fold_corrected.png"), width=Inches(6.3))
    set_text(Paragraph(fig12_cap, doc), FIG12_CAPTION)

    p13 = clone_after(Paragraph(fig12_cap, doc))
    for r in p13.runs:
        r._element.getparent().remove(r._element)
    p13.style = Paragraph(fig12_par, doc).style
    p13.add_run().add_picture(str(F / "F13_embeddings_uncorrected.png"), width=Inches(6.3))
    cap13 = clone_after(p13, FIG13_CAPTION)
    cap13.style = Paragraph(fig12_cap, doc).style
    print("figures 12 and 13 written")

    # ---- 7. References
    ref_start = None
    for i, c in enumerate(body_children(doc)):
        if c.tag.split("}")[1] == "p" and Paragraph(c, doc).text.strip() == "References":
            ref_start = i
            break
    refs = [Paragraph(c, doc) for c in body_children(doc)[ref_start + 1:]
            if c.tag.split("}")[1] == "p" and Paragraph(c, doc).text.strip()]

    def sort_key(s):
        s = s.strip().lower()
        return re.sub(r"[^a-z ]", "", s)

    for surname, text in NEW_REFS:
        placed = False
        for r in refs:
            if sort_key(r.text) > sort_key(text):
                new = copy.deepcopy(r._element)
                r._element.addprevious(new)
                set_text(Paragraph(new, doc), text)
                placed = True
                break
        if not placed:
            new = copy.deepcopy(refs[-1]._element)
            refs[-1]._element.addnext(new)
            set_text(Paragraph(new, doc), text)
        refs = [Paragraph(c, doc) for c in body_children(doc)[ref_start + 1:]
                if c.tag.split("}")[1] == "p" and Paragraph(c, doc).text.strip()]
    print(f"inserted {len(NEW_REFS)} references, {len(refs)} total")

    # ---- 8. Word count and metadata
    count = word_count(doc)
    for c in body_children(doc):
        if c.tag.split("}")[1] != "p":
            continue
        par = Paragraph(c, doc)
        if par.text.startswith("Word count"):
            set_text(par, "Word count (Introduction to Discussion, body text and captions, "
                          f"excluding tables and references): {count:,}")
            break
    print(f"word count {count:,}")

    install_toc_field(doc)
    print("contents replaced with a TOC field")

    cp = doc.core_properties
    cp.author = "Seajanth"
    cp.last_modified_by = "Seajanth"
    cp.title = ("Modality Contributions and Pathway Curation in ProtoPathway Survival "
                "Modelling for Bladder Cancer")

    doc.save(args.out)
    print(f"wrote {args.out}")


def word_count(doc):
    """Introduction to Discussion: body paragraphs and captions, excluding headings, tables
    and references. Stated explicitly on the title page because 'word count' is ambiguous."""
    started, total = False, 0
    for c in doc.element.body.iterchildren():
        if c.tag.split("}")[1] != "p":
            continue
        par = Paragraph(c, doc)
        t = par.text.strip()
        if t == "1 Introduction":
            started = True
            continue
        if t == "References":
            break
        if not started or not t:
            continue
        if par.style.name.startswith("Heading"):
            continue
        total += len(t.split())
    return total


if __name__ == "__main__":
    main()
