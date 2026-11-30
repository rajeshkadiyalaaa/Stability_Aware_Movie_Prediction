"""Fill the SRM template with the SAPR study as a publication-style paper -> SAPR_Publication_Report.docx.

Built from the SRM university report template, which is not included in this repository (set SAPR_TEMPLATE to its path). Cover page, the template's DECLARATION (page 2), a table of contents
(page 3), then the paper; the AI-usage declaration of the project report is left out. Chapters run on without page
breaks, as in a journal paper. Page numbers sit in the footer of every page except the cover. The contents' page numbers come from
results/paper_toc_pages.json, written by scripts/paper_toc_pages.py: run this script, that one, then this one again.

Times New Roman throughout: chapter headings 14 pt bold, subheadings 12 pt bold, body 12 pt regular.
Every number is read from results/ so the text cannot drift from the data.
"""
import json
import math
import os
import pickle
import re
import shutil
import sys
from pathlib import Path

import docx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SRC, DST = ROOT / "Project report template.docx", ROOT / "SAPR_Publication_Report.docx"
SRC = Path(os.environ.get("SAPR_TEMPLATE", SRC))  # override when the template is not in the working tree
TOC_JSON = ROOT / "results" / "paper_toc_pages.json"
R, FIG = ROOT / "results", ROOT / "results" / "figures" / "v3"
TITLE = "Stability-Aware Popularity Re-Ranking for Movie Recommendation"
TEAM = [("Kadiyala Rajesh", "AP26122060001"), ("Matta Vikas", "AP26122060020"),
        ("Nallapathi Rashmika", "AP26122060004")]
FONT = "Times New Roman"

# ---------------------------------------------------------------- data
S = pd.read_csv(R / "v3" / "test" / "summary_all.csv").set_index("method")
CI = pd.read_csv(R / "v3" / "test" / "ci.csv")
SEL = json.loads((R / "v3" / "val" / "selected.json").read_text())
GV = pd.read_csv(R / "v3" / "val" / "grid_cons.csv")
PREP = json.loads((R / "prep_log.json").read_text())
PH_T = pickle.loads((ROOT / "data" / "processed" / "v3_phase_test.pkl").read_bytes())
PH_V = pickle.loads((ROOT / "data" / "processed" / "v3_phase_val.pkl").read_bytes())
SCALE_P = pd.read_csv(R / "scaling" / "prep_summary.csv")
SCALE_M = pd.read_csv(R / "scaling" / "model.csv")
ENV = json.loads((R / "scaling" / "environment.json").read_text())
TIM = json.loads((R / "v3" / "timing.json").read_text())
from sapr.config import MIN_POS  # noqa: E402

# several chained six-monthly updates with the score-blending baseline (results/multi, the primary test)
from sapr import multi as MU  # noqa: E402

FIGM = ROOT / "results" / "figures" / "multi"
SM_ = pd.read_csv(R / "multi" / "test" / "summary_all.csv").set_index("method")
CIM = pd.read_csv(R / "multi" / "test" / "ci.csv")
SELM = json.loads((R / "multi" / "val" / "selected.json").read_text())
GM = pd.read_csv(R / "multi" / "val" / "grid.csv")
PUM_U = pd.read_csv(R / "multi" / "test" / "per_update.csv")
_pum = pd.read_parquet(R / "multi" / "test" / "repeat0" / "per_user.parquet", columns=["userId", "update", "method",
                                                                                         "upd_jaccard"])
_pum = _pum[_pum.method == "B1"]
nm_users = _pum.userId.nunique()
nm_per_upd = _pum.groupby("update").userId.nunique()
nm_ret = _pum.dropna(subset=["upd_jaccard"]).userId.nunique()
UPD_M = sorted(PUM_U["update"].unique())
M_DATES = {j: MU.utc(MU.T(j)) for j in range(MU.ERAS["val"][0], MU.ERAS["test"][1] + 2)}


def vm(m, col):
    return SM_.loc[m, col]


def cim(comp, met):
    return CIM[(CIM.comparison == comp) & (CIM.metric == met)].iloc[0]


def cism(comp, met, d=4):
    r = cim(comp, met)
    out = f"{r['mean']:+.{d}f} [{r.lo:+.{d}f}, {r.hi:+.{d}f}]"
    return out.replace(f"-{0:.{d}f}", f"+{0:.{d}f}")  # no negative zero


def gm(cand, lam, eta=0.0, alpha=0.0):
    return GM[(GM.cand == cand) & (GM.lam == lam) & (GM.eta == eta) & (GM.alpha == alpha)].iloc[0]


gm_b1 = gm("cons", 0)
gm_sapr, gm_b5 = gm("cons", SELM["sapr_lam"], SELM["sapr_eta"]), gm("blend", SELM["b5_lam"], alpha=SELM["b5_alpha"])
# the text below states these facts; stop the build if the data ever disagree
assert not any(SELM[k] for k in ("sapr_fallback", "b5_fallback", "sapr98_fallback", "b5_98_fallback"))
assert SELM["b5_alpha"] > 0 and SELM["b5_98_alpha"] > 0, "text assumes the blending baseline does blend"
assert not cim("SAPR-B5", "ndcg").significant and cim("SAPR-B5", "upd_jaccard").significant
assert cim("SAPR-B5", "upd_jaccard").updates_same_sign == len(UPD_M)
assert cim("SAPR-B5", "retrain_jaccard")["mean"] < 0 and cim("SAPR-B5", "miscal")["mean"] > 0
assert cim("SAPR98-B5_98", "upd_jaccard").significant and not cim("SAPR98-B5_98", "ndcg").significant
assert cim("B3-B1", "upd_jaccard").significant and cim("B3-B1", "upd_jaccard")["mean"] < 0
assert SELM["cont_eta"] == max(MU.ETAS), "text says continuity-only picked the largest eta"
assert vm("SAPR", "upd_rbo") > vm("B5", "upd_rbo") > vm("B1", "upd_rbo")
assert cim("B3-B1", "upd_jaccard").updates_same_sign == len(UPD_M), "contribution 1 says lower in all five updates"
_sig = CIM[CIM.significant]
min_same_sign = int(_sig.updates_same_sign.min())
sapr_upd_range = PUM_U[PUM_U.method == "SAPR"].upd_jaccard.agg(["min", "max"])

# addendum (results/multi/protocol_addendum.md): matched accuracy, published re-rankers and new releases
_TA = R / "multi" / "test_addendum"
SA = pd.read_csv(_TA / "summary_all.csv").set_index("method")
CIA = pd.read_csv(_TA / "ci.csv")
SELA = json.loads((R / "multi" / "val" / "addendum" / "selected.json").read_text())
DESC = pd.read_csv(_TA / "descriptives.csv")
from sapr import multi_add as MA  # noqa: E402


def va(m, col):
    return SA.loc[m, col]


def npct(m):  # test NDCG@10 as a percentage of the consensus
    return 100 * va(m, "ndcg") / va("B1", "ndcg")


def cia(comp, met):
    return CIA[(CIA.comparison == comp) & (CIA.metric == met)].iloc[0]


def cisa(comp, met, d=3):
    r = cia(comp, met)
    out = f"{r['mean']:+.{d}f} [{r.lo:+.{d}f}, {r.hi:+.{d}f}]"
    return out.replace(f"-{0:.{d}f}", f"+{0:.{d}f}")  # no negative zero


_dl = DESC[DESC["update"] == -99].groupby(["method", "kind"]).value.sum().unstack()
_kd = DESC[DESC["update"] == -99].groupby(["method", "kind"]).value.mean().unstack()
DELAY = {m: {k: 100 * _dl.loc[m, f"delay_{k}"] / _dl.loc[m, [f"delay_{x}" for x in ("same", "one", "later", "never")]].sum()
             for k in ("same", "one", "later", "never")} for m in ("SAPR", "B5", "B4")}
for m in MU.METHODS:  # the addendum rerun reproduced the committed results exactly
    assert np.isclose(va(m, "upd_jaccard"), vm(m, "upd_jaccard")) and np.isclose(va(m, "ndcg"), vm(m, "ndcg"))
for comp in ("SAPR-CP97", "SAPR-CHI97", "SAPR98-B3", "SAPR98-CHI98", "SAPR98-DUOR", "SAPR98-CONT98"):
    assert not cia(comp, "ndcg").significant, f"text: {comp} has equal accuracy"
    assert cia(comp, "upd_jaccard").updates_same_sign == len(UPD_M)
for comp in ("SAPR-CP97", "SAPR-CHI97", "SAPR98-B3", "SAPR98-CHI98", "SAPR98-DUOR"):
    assert cia(comp, "upd_jaccard").significant and cia(comp, "upd_jaccard")["mean"] > 0
assert cia("SAPR-CP97", "miscal")["mean"] > 0 and cia("SAPR-CHI97", "miscal")["mean"] > 0, "CP and CP-chi2 calibrate better"
assert cia("SAPR98-DUOR", "miscal")["mean"] < 0 and cia("SAPR98-DUOR", "miscal").significant
assert not cia("SAPR98-DUOR", "miscal_chi").significant
assert cia("SAPR-DUOR", "ndcg").significant and cia("SAPR-DUOR", "ndcg")["mean"] < 0
assert cia("SAPR-SAPR0", "new_share").significant and cia("SAPR-SAPR0", "new_share")["mean"] < 0
assert cia("SAPR-SAPR0", "new_share").updates_same_sign == len(UPD_M)
assert va("SAPR", "new_share") > va("B5", "new_share") and va("SAPR", "new_share") > va("B1", "new_share")
assert SELA["cp97_lam"] == max(MU.LAMS), "text: CP97 picked the largest lambda"
new_drop = 100 * (1 - va("SAPR", "new_share") / va("SAPR0", "new_share"))
FLOOR_GROUPS = {"97%": ("SAPR", "B5", "CP97", "CHI97", "B4"), "98%": ("SAPR98", "B5_98", "B3", "CHI98", "CONT98")}
MATCH_MARGIN = 0.6  # percentage points of the consensus NDCG@10; the text calls settings within it "matched"
for _g in FLOOR_GROUPS.values():
    _v = [100 * va(m, "ndcg") / va("B1", "ndcg") for m in _g]
    assert max(_v) - min(_v) < MATCH_MARGIN, f"floor group {_g} is not matched within {MATCH_MARGIN} points"

prof = PH_T.P2[PH_T.n_pos2 >= MIN_POS].mean(0)
grp_counts = [int((PH_T.groups2 == g).sum()) for g in (0, 1, 2)]
n_ret_t = int(PH_T.v1_users.sum())


def v(m, col):
    return S.loc[m, f"{col}_mean"]


def ci(comp, met):
    return CI[(CI.comparison == comp) & (CI.metric == met)].iloc[0]


def cis(comp, met, d=4):
    r = ci(comp, met)
    return f"{r['mean']:+.{d}f} [{r.lo:+.{d}f}, {r.hi:+.{d}f}]"


def pct(a, b):
    return 100 * (a - b) / b


b1v = GV[(GV.lam == 0) & (GV.eta == 0)].iloc[0]
b3v = GV[(GV.lam == SEL["cp_cons_lam"]) & (GV.eta == 0)].iloc[0]
sav = GV[(GV.lam == SEL["sapr_lam"]) & (GV.eta == SEL["sapr_eta"])].iloc[0]
# equal-floor check (reviewer finding): what each selection rule picks when both use the same NDCG floor
_cp97 = GV[(GV.eta == 0) & (GV.ndcg >= 0.97 * b1v.ndcg)].sort_values(["miscal", "lam"]).iloc[0]
_sa98 = GV[(GV.ndcg >= 0.98 * b1v.ndcg) & (GV.miscal <= 0.6 * b1v.miscal)].sort_values(
    ["upd_jaccard", "eta", "lam"], ascending=[False, True, True]).iloc[0]
assert _sa98.eta == 0, "equal-floor text assumes SAPR rule picks eta = 0 at a 98% floor"
marg_sa, marg_cp = sav.ndcg - 0.97 * b1v.ndcg, b3v.ndcg - 0.98 * b1v.ndcg
import datetime as _dt  # noqa: E402
early_date = _dt.datetime.fromtimestamp(SEL["early_cutoff"], _dt.timezone.utc).strftime("%Y-%m-%d")
gap_val = (PREP["cutoff1"] - SEL["early_cutoff"]) / (365.25 * 86400)
gap_test = (PREP["cutoff2"] - PREP["cutoff1"]) / (365.25 * 86400)
grow_test = PREP["counts"]["val"]["ratings"] / PREP["counts"]["train"]["ratings"]
gap_val = (PREP["cutoff1"] - SEL["early_cutoff"]) / (365.25 * 86400)  # validation update length in years
grow_val = PREP["counts"]["train"]["ratings"] / math.ceil(0.9 * PREP["counts"]["train"]["ratings"]) - 1  # nearest-rank 90%
p25c = SCALE_P[(SCALE_P.target == SCALE_P.target.max()) & (SCALE_P["mode"] == "cold")].iloc[0]
p25w = SCALE_P[(SCALE_P.target == SCALE_P.target.max()) & (SCALE_P["mode"] == "cached")].iloc[0]
m25 = SCALE_M.iloc[-1]
fit_secs = [json.loads(p.read_text())["seconds"] for p in (ROOT / "data" / "processed").glob("factors_v3early_*.json")]

# ---------------------------------------------------------------- document helpers
shutil.copyfile(SRC, DST)
doc = docx.Document(DST)


def set_font(run, size, bold=None, italic=None):
    run.font.name = FONT
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)


for sty, size in (("normal", 12), ("Heading 1", 14), ("Heading 2", 12)):
    st = doc.styles[sty]
    st.font.name = FONT
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    if sty != "normal":
        st.font.bold = True


def replace_in(p, old, new):
    for r in p.runs:
        if old in r.text:
            r.text = r.text.replace(old, new)
            return True
    return False


paras = doc.paragraphs
replace_in(paras[0], "PROJECT TITLE", TITLE)
for i, (name, rid) in enumerate(TEAM):
    replace_in(paras[5 + i], f"Team Member {i + 1}  (AP2612206000{i + 1})", f"{name} ({rid})")
    replace_in(paras[27 + i], f"Team Member {i + 1} (AP2612206000{i + 1})", f"{name} ({rid})")
    for r in paras[27 + i].runs:  # the team signs by hand: drop the template's "<Signature>" placeholder
        r.text = r.text.replace("<Signature>", "")
replace_in(paras[22], "____________________________", TITLE)

# keep the cover and the DECLARATION: drop the template from ABSTRACT to the end (keep the section properties)
body = doc.element.body
start = next(p._p for p in doc.paragraphs if p.text.strip() == "ABSTRACT")
el = start
while el is not None:
    nxt = el.getnext()
    if el.tag != qn("w:sectPr"):
        body.remove(el)
    el = nxt
# drop the template's blank paragraphs after "Place:"; an explicit page break follows
while (doc.paragraphs[-1].text.strip() == "" and not doc.paragraphs[-1]._p.xpath(".//w:drawing")
       and "w:br" not in doc.paragraphs[-1]._p.xml):
    body.remove(doc.paragraphs[-1]._p)
assert doc.paragraphs[-1].text.strip().startswith("Place:")


def page_break():
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)


def H1(text):
    p = doc.add_paragraph(style="Heading 1")
    set_font(p.add_run(text), 14, bold=True)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True


_SMALL = {"and", "or", "of", "the", "for", "in", "on", "with", "to", "a", "an", "from", "by", "vs", "at"}


def _title(text):
    num, sep, rest = text.partition("  ")
    if not sep:
        return text
    words = rest.split(" ")
    return num + sep + " ".join(w if not w or (i and w.lower() in _SMALL) else w[0].upper() + w[1:]
                                for i, w in enumerate(words))


def H2(text):
    text = _title(text)
    p = doc.add_paragraph(style="Heading 2")
    set_font(p.add_run(text), 12, bold=True)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)


_SUB = re.compile(r"(?<=[A-Za-zΣα-ωΑ-Ω])_(\{[^}]+\}|[A-Za-z0-9]+)")  # p_u, L_prev, z_j, Σ_j -> real subscripts


def _runs(p, text, size, italic=False, sub=True):
    pos = 0
    for m in (_SUB.finditer(text) if sub else ()):
        if m.start() > pos:
            set_font(p.add_run(text[pos:m.start()]), size, italic=italic)
        r = p.add_run(m.group(1).strip("{}"))
        set_font(r, size, italic=italic)
        r.font.subscript = True
        pos = m.end()
    if pos < len(text):
        set_font(p.add_run(text[pos:]), size, italic=italic)


def P(text, lead=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, italic=False, sub=True):
    p = doc.add_paragraph()
    if lead:
        set_font(p.add_run(lead), 12, bold=True)
    _runs(p, text, 12, italic=italic, sub=sub)
    p.alignment = align
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.0  # single spacing, as in journal papers
    return p


def BUL(items):
    for it in items:
        lead, _, rest = it.partition(":: ")
        p = P(rest if rest else it, lead=(lead + ": ") if rest else None)
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.2)
        p.runs[0].text = "• " + p.runs[0].text


def EQ(text, num=None):
    if num is None:
        return P(text, align=WD_ALIGN_PARAGRAPH.CENTER, italic=True)
    p = P(f"\t{text}", align=WD_ALIGN_PARAGRAPH.LEFT, italic=True)  # centred equation, upright number at the right
    set_font(p.add_run(f"\t({num})"), 12)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(3.135), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(6.27), WD_TAB_ALIGNMENT.RIGHT)
    return p


fig_n, tab_n = [0], [0]
CAPS = {"Figure": [], "Table": []}


def _fchar(p, kind):
    r = p.add_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), kind)
    r._r.append(fc)


def fld_begin(p, instr):
    _fchar(p, "begin")
    r = p.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r._r.append(it)
    _fchar(p, "separate")


def fld_end(p):
    _fchar(p, "end")


def CAPTION(kind, n, caption, bold=False, italic=False):
    """'Figure n. caption' with a SEQ field, so Word/WPS can build the lists of figures and tables."""
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(6)
    c.paragraph_format.keep_with_next = kind == "Table"
    set_font(c.add_run(f"{kind} "), 12, bold=bold, italic=italic)
    fld_begin(c, f"SEQ {kind} \\* ARABIC")
    set_font(c.add_run(str(n)), 12, bold=bold, italic=italic)
    fld_end(c)
    set_font(c.add_run(f". {caption}"), 12, bold=bold, italic=italic)
    CAPS[kind].append(f"{kind} {n}. {caption}")
    return c


def FIGURE(path, caption, width=6.2):
    fig_n[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    p.paragraph_format.keep_with_next = True
    CAPTION("Figure", fig_n[0], caption, italic=True)
    return fig_n[0]


def ALGO(title, lines, size=11):
    """Journal-style algorithm box: rule, bold title, rule, steps, rule. Each line is (indent level, lead, text);
    the lead (step number or 'Input:') is bold and wrapped text hangs under the text, not the lead."""
    t = doc.add_table(rows=2, cols=1)
    t.style = None
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    t.columns[0].width = Inches(6.27)
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")  # keep the box on one page
        cs.set(qn("w:val"), "true")
        trPr.append(cs)
        cell = row.cells[0]
        cell.width = Inches(6.27)
        tcPr = cell._tc.get_or_add_tcPr()
        borders = OxmlElement("w:tcBorders")
        for side, sz in (("top", "12" if ri == 0 else "6"), ("bottom", "6" if ri == 0 else "12"),
                         ("left", None), ("right", None)):
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "single" if sz else "nil")
            if sz:
                b.set(qn("w:sz"), sz)
                b.set(qn("w:color"), "000000")
            borders.append(b)
        tcPr.append(borders)
    head = t.rows[0].cells[0].paragraphs[0]
    set_font(head.add_run(title), size, bold=True)
    head.paragraph_format.keep_with_next = True
    head.paragraph_format.space_before = Pt(2)
    head.paragraph_format.space_after = Pt(2)
    body = t.rows[1].cells[0]
    for k, (level, lead, text) in enumerate(lines):
        p = body.paragraphs[0] if k == 0 else body.add_paragraph()
        hang = 0.25 if lead and lead[0].isdigit() else 0.62
        p.paragraph_format.left_indent = Inches(0.05 + 0.3 * level + hang)
        p.paragraph_format.first_line_indent = Inches(-hang)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.05 + 0.3 * level + hang))
        p.paragraph_format.space_before = Pt(3 if k == 0 else 0)
        p.paragraph_format.space_after = Pt(3 if k == len(lines) - 1 else 1)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.keep_with_next = k < len(lines) - 1
        if lead:
            set_font(p.add_run(lead + "\t"), size, bold=True)
        _runs(p, text, size)
    gap = doc.add_paragraph()
    gap.paragraph_format.space_after = Pt(0)
    gap.paragraph_format.line_spacing = Pt(6)


def TABLE(header, rows, caption, widths=None, size=10, sub=False):
    tab_n[0] += 1
    CAPTION("Table", tab_n[0], caption, bold=True)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = None
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    mar = OxmlElement("w:tblCellMar")  # narrow cell padding (0.03 in) so numeric cells stay on one line
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), "45")
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    t._tbl.tblPr.append(mar)
    if widths:  # grid widths, which LibreOffice/WPS honour (cell widths alone are ignored there)
        t.autofit = False
        for col, w in zip(t.columns, widths):
            col.width = Inches(w)
    for ri, row in enumerate(t.rows):  # repeat the header row after a page break; keep rows whole
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        trPr.append(cs)
        if ri == 0:
            th = OxmlElement("w:tblHeader")
            th.set(qn("w:val"), "true")
            trPr.append(th)
    for ri, vals in enumerate([header] + rows):
        for ci_, val in enumerate(vals):
            cell = t.rows[ri].cells[ci_]
            if widths:
                cell.width = Inches(widths[ci_])
            tcPr = cell._tc.get_or_add_tcPr()
            borders = OxmlElement("w:tcBorders")
            for side in ("top", "left", "bottom", "right"):
                b = OxmlElement(f"w:{side}")
                b.set(qn("w:val"), "single")
                b.set(qn("w:sz"), "4")
                b.set(qn("w:color"), "808080")
                borders.append(b)
            tcPr.append(borders)
            if ri == 0:
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:fill"), "E7EBEF")
                tcPr.append(shd)
            para = cell.paragraphs[0]
            para.paragraph_format.space_before = Pt(1)
            para.paragraph_format.space_after = Pt(1)
            para.paragraph_format.line_spacing = 1.0
            if sub and ri > 0 and str(val):  # real subscripts (p_u, L_prev); empty cells keep the table font size
                _runs(para, str(val), size)
            else:
                set_font(para.add_run(str(val)), size, bold=ri == 0)
    gap = doc.add_paragraph()  # small gap after the table instead of a full blank line
    gap.paragraph_format.space_before = Pt(0)
    gap.paragraph_format.space_after = Pt(0)
    gap.paragraph_format.line_spacing = Pt(6)
    return tab_n[0]



# ---------------------------------------------------------------- derived numbers
SP = SCALE_P.set_index(["target", "mode"])
SM = SCALE_M.set_index("target")
t1c, t25c = SP.loc[(1000000, "cold")].prep_total_median, SP.loc[(25000095, "cold")].prep_total_median
t25w = SP.loc[(25000095, "cached")].prep_total_median
mem1, mem25 = SP.loc[(1000000, "cold")].peak_mb_median / 1024, SP.loc[(25000095, "cold")].peak_mb_median / 1024
als1, als5, als10, als25 = (SM.loc[t].als_seconds for t in (1000000, 5000000, 10000000, 25000095))
als_mem10, als_mem25 = SM.loc[10000000].als_peak_mb, SM.loc[25000095].als_peak_mb
fit_mean = float(np.mean(fit_secs)) if fit_secs else float("nan")
cand1, cand3 = TIM["candidates_single_ms_per_user"], TIM["candidates_consensus_ms_per_user"]
rr_cp, rr_sapr = TIM["rerank_cp_ms_per_user"], TIM["rerank_sapr_ms_per_user"]

# ---------------------------------------------------------------- PAGE NUMBERS AND CONTENTS
_sec = doc.sections[0]
_sec.different_first_page_header_footer = True  # the cover stays unnumbered
_fp = _sec.footer.paragraphs[0] if _sec.footer.paragraphs else _sec.footer.add_paragraph()
_fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fld_begin(_fp, "PAGE")
set_font(_fp.add_run("1"), 11)
fld_end(_fp)

page_break()
_tp = doc.add_paragraph()
_tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
_tp.paragraph_format.space_after = Pt(12)
set_font(_tp.add_run("TABLE OF CONTENTS"), 14, bold=True)
TOC_MARK = doc.add_paragraph()  # the entries are inserted before it once every heading exists
page_break()
p = doc.add_paragraph(style="Heading 1")
set_font(p.add_run("ABSTRACT"), 14, bold=True)
ABSTRACT = (
    "Movie platforms retrain their recommendation models as new ratings arrive, and each retraining can reshuffle "
    "the lists that users see. Existing methods that correct popularity bias re-rank each list so that its mix of "
    "popular, mid-popular and niche movies matches the user's history, but they consider one model version at a "
    "time and do not measure how much lists change after an update, while the methods that stabilise lists require "
    "retraining the model. To address these limitations, we propose Stability-Aware Popularity Re-Ranking (SAPR), a "
    "post-processing method that picks each user's top-10 movies by three criteria: how relevant a movie is, how "
    "well the list keeps the user's popularity mix, and a small bonus for movies the previous model recommended. "
    f"Using Apache Spark, we evaluated it on MovieLens 25M over five six-monthly model updates (2017–2019, {nm_users:,} users), with "
    "settings chosen on earlier data and compared at matched accuracy against score blending and two published "
    "re-rankers, Chi-Square calibrated popularity (CP) and DUoR. The overlap between each user's old and new list "
    f"was {vm('SAPR', 'upd_jaccard'):.3f} for SAPR, against {va('B5', 'upd_jaccard'):.3f} for score blending, "
    f"{va('CP97', 'upd_jaccard'):.3f} for CP and {va('CHI97', 'upd_jaccard'):.3f} for Chi-Square CP, and its "
    f"popularity miscalibration was {abs(pct(vm('SAPR', 'miscal'), vm('B1', 'miscal'))):.0f}% lower than the "
    "uncalibrated model's. Part of this gain is built into the bonus itself; in return, CP and Chi-Square CP stayed "
    f"better calibrated and SAPR recommended {new_drop:.0f}% fewer new releases. Because SAPR needs no retraining "
    "and takes under one millisecond per user, platforms can add it to an existing recommender.")
assert len(ABSTRACT.split()) < 250, f"abstract has {len(ABSTRACT.split())} words"
P(ABSTRACT)
P("Keywords: movie recommendation; popularity bias; calibrated recommendation; re-ranking; recommendation "
  "stability; model updates; Apache Spark; MovieLens.", italic=True)
# ---------------------------------------------------------------- 1 INTRODUCTION
H1("1  INTRODUCTION")
P("Movie and streaming platforms recommend titles from catalogues of tens of thousands of movies to millions of "
  "users. The MovieLens 25M benchmark alone holds 25,000,095 ratings of 59,047 movies by 162,541 users "
  "⟦harper2015,movielens25m⟧. At this scale, recommendation models are trained on distributed engines such as "
  "Apache Spark ⟦zaharia2016⟧. The models are retrained as new ratings arrive, and every retraining produces a "
  "model whose recommendations can differ from those of the previous one ⟦milanifard2016⟧. Two properties of the "
  "resulting lists matter to users: a popularity mix that suits their taste, and lists that do not change without "
  "reason when the model is updated.")
P("The first property concerns popularity bias. Collaborative filtering gives popular movies more evidence, "
  "higher scores and therefore more exposure ⟦abdollahpouri2021⟧. This bias narrows what users discover and has "
  "been studied extensively in recommender systems ⟦klimashevskaia2024survey⟧. Calibrated recommendation counters "
  "it by re-ranking a list so that its mix of item types matches the user's history ⟦steck2018⟧. Calibrated "
  "popularity (CP) re-ranking applies this idea to popular, mid-popular and niche movies ⟦abdollahpouri2021⟧.")
P("The second property concerns stability across model updates. Lists that change substantially after a "
  "retraining, although the user's behaviour has not changed, make a recommender less consistent "
  "⟦adomavicius2012⟧. Such changes may affect user experience ⟦oh2024finest⟧. Lists should not be frozen either, "
  "because users also value change over time ⟦lathia2010⟧. Matrix factorisation is least stable for less popular "
  "items ⟦damico2022⟧. The two properties may therefore conflict, possibly because calibration promotes the "
  "mid-popular and niche movies whose scores move most between retrainings; this mechanism is not tested here. A "
  "measurement on MovieLens 25M motivated this study: after a model update, calibrated lists kept fewer of their "
  "movies than uncalibrated ones (Section 4).")
P("Existing methods address the two properties separately. Calibrated re-rankers adjust the list of one model "
  "version and do not measure how it changes after retraining "
  "⟦abdollahpouri2021,yalcin2025,gulsoy2025duor,dasilva2025tist⟧. In-training debiasing changes the data, the loss "
  "or the model, so every adjustment requires retraining ⟦gulsoy2025equirate,li2026dualpop⟧. Stability methods "
  "such as bagging, anchoring, distillation and rank-preserving fine-tuning also act on training and do not "
  "consider popularity calibration ⟦adomavicius2015,milanifard2016,jiang2022,oh2024finest⟧. A method is therefore "
  "needed that keeps calibrated lists stable across model updates without retraining and at a small cost in "
  "accuracy.")
P("The novelty of this work is Stability-Aware Popularity Re-Ranking (SAPR), a post-processing re-ranker that adds "
  "a continuity bonus for the movies the previous model recommended to the CP objective. SAPR needs no change to "
  "model training and works with any scoring model; here it re-ranks candidates from three implicit alternating "
  "least squares (ALS) models ⟦hu2008⟧. The study asks whether such a continuity term can improve stability while "
  "preserving calibration under a fixed accuracy budget. The major contributions of this work are as follows.")
BUL([f"We show that standard popularity calibration makes lists less stable over five chained six-monthly model "
     f"updates on MovieLens 25M (update stability {vm('B3', 'upd_jaccard'):.3f} against "
     f"{vm('B1', 'upd_jaccard'):.3f}, lower in all five updates).",
     "We propose SAPR, a greedy re-ranker that combines relevance, the CP miscalibration penalty and a continuity "
     "bonus in one objective, a list-level form of anchoring a new model to the previous one ⟦milanifard2016⟧.",
     "We evaluate SAPR at matched accuracy against score blending and two published re-rankers, Chi-Square CP and "
     "DUoR, and measure churn, calibration stability and how quickly new releases enter lists "
     "⟦yalcin2025,gulsoy2025duor⟧.",
     "An ablation study separates the calibration term, the continuity term and the three-model consensus, a known "
     "ensemble technique that is not claimed as new ⟦adomavicius2015⟧.",
     "We provide a reproducible Apache Spark pipeline for 25 million ratings with a frozen validation-then-test "
     "protocol, paired bootstrap statistics and 68 automated tests."])
P("The rest of this paper is organised as follows. Section 2 reviews related work, Section 3 describes the "
  "proposed method and the experimental protocol, Section 4 presents the results and discussion, and Section 5 "
  "concludes the paper.")

# ---------------------------------------------------------------- 2 LITERATURE REVIEW
H1("2  LITERATURE REVIEW")
P("In this section, recent work on popularity bias and recommendation stability is briefly discussed. Popularity "
  "bias has been studied extensively in recommender systems ⟦klimashevskaia2024survey⟧. Steck introduced "
  "calibrated recommendation, which re-ranks a list so that its distribution over item classes matches the user's "
  "history ⟦steck2018⟧. Abdollahpouri et al. applied the idea to popularity with CP, which uses head, mid and tail "
  "item groups ⟦abdollahpouri2021⟧. The reviewed work falls into three groups: calibrated re-ranking, popularity "
  "debiasing during training, and recommendation stability across model updates.")
P("Calibrated re-ranking adjusts the final list after a model has scored the items. Yalçın (2025) compared "
  "divergence functions inside CP on MovieLens-1M and Douban Book and found that Chi-Square calibrated more strongly "
  "at a cost to precision, whereas Jensen–Shannon preserved more accuracy ⟦yalcin2025⟧. Gulsoy et al. (2025) "
  "proposed DUoR, which splits items into popular and unpopular sets and moves each list toward the user's "
  "popularity inclination; across several algorithms it ranked first on diversity and fairness "
  "⟦gulsoy2025duor⟧. Da Silva, Jannach and Durão (2025) built the target distribution with time weighting and an "
  "entropy-based treatment of item features and lowered miscalibration on four datasets ⟦dasilva2025tist⟧. These "
  "re-rankers work on one model snapshot, so how calibrated lists change when the model is retrained is left open.")
P("A second group removes popularity bias during training. EquiRate injects synthetic ratings for less popular "
  "items before training and improved diversity on three datasets ⟦gulsoy2025equirate⟧. DualPop treats popularity "
  "as partly a user preference and removes its harmful part by counterfactual inference ⟦li2026dualpop⟧. Zoralioglu "
  "and Yalcin (2026) simulated repeated feedback loops and found that niche-focused users lose most of their "
  "calibration over the cycles ⟦zoralioglu2026⟧. Methods in this group change the data, the loss or the model, so every "
  "adjustment means retraining, and list stability across model versions is not measured.")
P("The third group concerns recommendation stability. Adomavicius and Zhang defined recommendation stability "
  "⟦adomavicius2012⟧. They later improved it with bagging ⟦adomavicius2015⟧. D'Amico et al. showed that matrix "
  "factorisation is least stable for less popular items ⟦damico2022⟧. Milani Fard et al. reduced prediction churn "
  "between model versions by anchoring the new model to the old one ⟦milanifard2016⟧. Jiang et al. reduced churn by "
  "distillation from the previous model ⟦jiang2022⟧. Oh et al. (2024) fine-tuned sequential recommenders with "
  "rank-preserving regularisation (FINEST) and raised list overlap without reducing accuracy ⟦oh2024finest⟧. "
  "Lavoura et al. (2026) profiled algorithms by stability and plasticity across retraining ⟦lavoura2026⟧. "
  "Anchoring, distillation and rank-preserving fine-tuning all act on model training, so each setting needs "
  "retraining, and none considers popularity calibration.")
P("Table 1 compares the reviewed studies by method, data, key finding and limitation, with SAPR in the last row.")
TABLE(["Ref.", "Method", "Dataset(s)", "Key finding", "Limitation for this problem"],
      [["⟦yalcin2025⟧", "CP, alternative divergences", "ML-1M, Douban Book", "Chi-Square calibrates more",
        "Single model snapshot"],
       ["⟦gulsoy2025duor⟧", "DUoR dynamic re-ranking", "ML-1M, Douban Book, Yelp", "Best diversity, fairness",
        "Single model snapshot"],
       ["⟦dasilva2025tist⟧", "Time- and entropy-based profiles", "ML-20M and three others", "Lower miscalibration",
        "Changes target, not stability"],
       ["⟦gulsoy2025equirate⟧", "Synthetic rating injection", "ML-1M, Douban Book, Yelp", "Higher diversity",
        "Requires retraining"],
       ["⟦li2026dualpop⟧", "Counterfactual debiasing", "Three datasets", "Beats six baselines",
        "Training-time, no list stability"],
       ["⟦zoralioglu2026⟧", "Feedback-loop simulation", "ML-1M, Personality 2018", "Niche users lose calibration",
        "Analysis only"],
       ["⟦oh2024finest⟧", "Rank-preserving fine-tuning", "LastFM, Foursquare, Reddit", "Higher RBO and Jaccard",
        "No popularity calibration"],
       ["⟦lavoura2026⟧", "Stability–plasticity protocol", "Goodreads", "UserKNN most stable",
        "Measurement only"],
       ["This work", "Calibration plus continuity", "MovieLens 25M", "Calibration–stability trade-off",
        "One dataset, offline"]],
      "Comparison of the reviewed 2024–2026 studies and SAPR.", widths=[0.5, 1.5, 1.45, 1.5, 1.32], size=8)
P("Despite these developments, each group leaves part of the problem open. Calibrated re-rankers do not measure "
  "how lists change after retraining ⟦yalcin2025,gulsoy2025duor,dasilva2025tist⟧. In-training debiasing needs "
  "retraining for every setting ⟦gulsoy2025equirate,li2026dualpop⟧. Stability methods act on training and ignore "
  "popularity calibration ⟦adomavicius2015,milanifard2016,jiang2022,oh2024finest⟧. We introduce SAPR, which "
  "applies continuity at the re-ranking stage: it needs no retraining, works with any scoring model, acts directly "
  "on the list a user receives and shares one objective with the calibration target. Table 2 in Section 3.3 "
  "contrasts it with representative methods. Feedback loops remain open, because previous lists are reconstructed "
  "offline from the old model and users do not react to them.")

# ---------------------------------------------------------------- 3 METHODOLOGY
H1("3  PROPOSED METHODOLOGY")
P("In this section, we present the proposed re-ranker, SAPR, and the protocol used to test it. SAPR aims to solve "
  "three problems: calibrated re-rankers ignore how lists change when the model is retrained, stability methods act "
  "on training so that every setting needs retraining, and any remedy must keep the loss in accuracy small. SAPR "
  "addresses them with one post-processing objective that adds a continuity bonus to calibrated popularity "
  "re-ranking over candidates from a three-model consensus. In the following subsections, we describe the "
  "architecture, the data, the scoring and the experimental procedure.")
H2("3.1  System architecture")
P("Figure 1 shows the system architecture. Spark preprocesses the MovieLens 25M ratings into chronological splits, "
  "popularity groups and user profiles; Spark MLlib trains three implicit ALS models for an old and an updated model, "
  "whose consensus scores yield 100 candidates per user; and the SAPR re-ranker selects each user's top-10 list "
  "from these candidates by relevance, popularity calibration and continuity with the user's previous list. Sections "
  "3.2–3.3 describe the components and Section 3.4 the experimental workflow.")
FIGURE(FIG / "fig_architecture_paper.png", "System architecture of SAPR. The dashed arrow carries the list the "
       "old model recommended to each user into the re-ranker.", width=6.0)
H2("3.2  Dataset and preprocessing")
P(f"The study uses MovieLens 25M ⟦harper2015,movielens25m⟧. Data preparation runs on PySpark {ENV['spark']} ⟦zaharia2016⟧. All ratings "
  "were read with an explicit schema, validated, checked for exact and conflicting duplicates, and split at the exact 70th and 85th percentile timestamps "
  f"({PREP['cutoff1_utc'][:10]} and {PREP['cutoff2_utc'][:10]}) into training, validation and test periods, so no "
  "future information enters training. Ratings of at least 4 are positive feedback, and movies a user has rated are "
  "never recommended. Users are evaluated if they have at least five training ratings in the model version and at "
  "least one positive, previously unrated movie in the held-out period. Movies are sorted by their number of training "
  "ratings and grouped as in CP: head (H) movies make up the top 20% of all interactions, tail (T) movies the "
  "bottom 20% and mid (M) movies the rest ⟦abdollahpouri2021⟧; treating the top 20% of movies as popular would "
  "instead place about 98% of ratings in that group and make every user look mainstream. The test phase has "
  f"{grp_counts[0]} H, {grp_counts[1]:,} M and {grp_counts[2]:,} T movies. A user's profile p_u is the share of H, M and T movies among their positive ratings, on average "
  f"{prof[0]:.0%}, {prof[1]:.0%} and {prof[2]:.0%}.")
H2("3.3  Consensus candidates and SAPR re-ranking")
P("Each model version has three Spark implicit ALS members that differ only in their random seed ⟦hu2008⟧. They use "
  "rank 40, regularisation 0.1 and 10 iterations. Rank and regularisation were chosen over {20, 40} × {0.05, 0.1} "
  "in the first version of this study, by training on the training period and measuring normalised discounted "
  "cumulative gain (NDCG@10) on the validation period; the test period was not used. The members' per-user "
  "standardised scores are averaged into a consensus score, as shown in Eq. (1).")
EQ("z(u, i) = (1/3) Σ_j z_j(u, i),   with z_j(u, ·) = standardise(U_j[u] · V_jᵀ)", num=1)
P("Where z_j(u, i) is the standardised score of member j ∈ {1, 2, 3} for user u and movie i, U_j[u] is the latent "
  "factor vector of u and V_j the movie factor matrix of member j, and standardise(·) subtracts the mean and divides "
  "by the standard deviation of u's scores over all movies. Averaging reduces seed-dependent changes and is a known "
  "ensemble technique similar to bagging ⟦adomavicius2015⟧. The 100 best-scoring movies that u has not rated form the "
  "candidate pool C, and the relevance r(i) of a candidate is its consensus score min–max scaled over C, so the best "
  "candidate has 1 and the worst 0. SAPR builds the top-K list L (K = 10) greedily: starting from an empty list, it "
  "adds at each step the candidate with the highest score S(i), computed using Eq. (2).")
EQ("S(i) = r(i) − λ · JS(p_u, q(L ∪ {i})) + η · 1[i ∈ L_prev(u)]", num=2)
P("Where i is a candidate not yet in L; λ ≥ 0 is the calibration weight; p_u is the user profile, the shares of "
  "head (H), mid (M) and tail (T) movies among u's positive ratings (Section 3.2); q(L ∪ {i}) is the H/M/T share of "
  "the list if i were added; JS(·, ·) is the divergence of Eq. (3); L_prev(u) is the top-10 list u received from the "
  "old model before the update; 1[i ∈ L_prev(u)] is 1 if i is in that list and 0 otherwise; and η ≥ 0 is the "
  "continuity bonus. The first term measures how likely u is to enjoy i. The second subtracts a penalty when adding i "
  "would move the popularity mix of the list away from u's own mix; this is the CP penalty ⟦abdollahpouri2021⟧, and "
  "λ sets how much it counts. The third adds the bonus η when the previous model recommended i to u, so a movie from the "
  "previous list is replaced only when a new candidate beats it by more than η in relevance and calibration "
  "combined. For example, with η = 0.1 and equal penalties, a movie from the previous list with r(i) = 0.80 stays ahead of "
  "a new movie with r(i) = 0.85, because 0.80 + 0.1 > 0.85. The penalty is the base-2 Jensen–Shannon divergence "
  "between two group distributions p and q, given in Eq. (3).")
EQ("JS(p, q) = ½ Σ_c p_c log₂(p_c / m_c) + ½ Σ_c q_c log₂(q_c / m_c),   with m = ½ (p + q)", num=3)
P("Where c runs over the groups H, M and T, p_c and q_c are the shares of group c in p and q, and m is their "
  "average; a term whose share is 0 counts as zero. JS is 0 when the list has exactly the user's mix and at most 1. "
  "With η = 0 SAPR reduces to CP, and with λ = 0 to continuity-only re-ranking. Users with fewer than five positive "
  "ratings skip the calibration term, and users without a previous list skip the continuity term.")
P("Algorithm 1 lists the steps for one user, where g(i) is the popularity group of movie i. Adding i changes the "
  "popularity mix of the list only through g(i), so the penalty is computed three times per step, once per group, "
  "instead of once per candidate. Building a list therefore takes O(K·|C|) operations per user.")
ALGO("Algorithm 1. SAPR re-ranking for one user u", [
    (0, "Input:", "candidate pool C with relevance r(i) and group g(i) for each movie i; user profile p_u; previous "
                  "list L_prev(u), possibly empty; weights λ and η; list length K = 10."),
    (0, "Output:", "the new top-K list L."),
    (0, "1.", "If u has fewer than five positive ratings, set λ = 0. If u has no previous list, set η = 0."),
    (0, "2.", "Set L to the empty list and the group counts n_H, n_M and n_T to 0."),
    (0, "3.", "For each position t = 1, 2, …, K, repeat steps 3.1 to 3.4:"),
    (1, "3.1", "For each group c ∈ {H, M, T}, compute d_c = JS(p_u, q_c), where q_c is the H/M/T mix of L "
               "after adding one movie of group c (Eq. (3))."),
    (1, "3.2", "For each movie i in C that is not yet in L, compute its score with Eq. (2): "
               + "S(i) = r(i) − λ · d_{g(i)} + η · 1[i ∈ L_prev(u)].".replace(" ", "\u00a0")),  # keep on one line
    (1, "3.3", "Select the movie i* with the highest S(i). If several movies share the highest score, select the "
               "one with the lowest movie ID."),
    (1, "3.4", "Append i* to L and add 1 to the count of its group, n_{g(i*)}."),
    (0, "4.", "Return L."),
])
P("The novelty of SAPR is its joint objective: popularity calibration and continuity with the list the previous "
  "model recommended are optimised in one greedy re-ranker, which is evaluated across chained chronological model "
  "updates. Table 2 contrasts SAPR with representative existing methods: its rows show whether each family "
  "calibrates popularity, which kind of stability it targets, where it acts, whether each setting needs retraining, "
  "whether it works with any model, and whether it was tested over chronological updates.")
TABLE(["Aspect", "Calibrated re-ranking ⟦abdollahpouri2021,gulsoy2025duor⟧", "In-training debiasing ⟦li2026dualpop⟧",
       "Bagging ⟦adomavicius2015⟧", "Anchoring, distillation ⟦milanifard2016,jiang2022⟧",
       "Rank-preserving (FINEST) ⟦oh2024finest⟧", "SAPR (this work)"],
      [["Popularity calibration", "Yes", "Partly", "No", "No", "No", "Yes"],
       ["Stability target", "None", "None", "Retrain variance", "Churn between versions", "Perturbations",
        "Previous list"],
       ["Stage", "Post-processing", "Model training", "Model ensembling", "Model training", "Fine-tuning",
        "Post-processing"],
       ["Retraining for each setting", "No", "Yes", "Yes", "Yes", "Yes", "No"],
       ["Model-agnostic", "Yes", "No", "Yes", "Yes", "Sequential only", "Yes"],
       ["Tested across chronological updates", "No", "No", "No", "No (random splits)", "No (simulated)", "Yes (five)"]],
      "Differences between SAPR and representative existing methods.",
      widths=[1.35, 0.9, 0.85, 0.8, 0.85, 0.8, 0.75], size=8)
H2("3.4  Experimental procedure")
_vu, _tu = list(range(MU.ERAS["val"][0] + 1, MU.ERAS["val"][1] + 1)), UPD_M
P("The main test follows a platform that retrains its model every six months. Model cutoffs are six months apart "
  f"and anchored at the validation/test boundary ({M_DATES[0]}); each model is trained on every rating before its "
  "cutoff and its update is evaluated on the following six months, so no future information enters training. The "
  f"validation era has five updates with updated models from {M_DATES[_vu[0]]} to {M_DATES[_vu[-1]]}, and the test "
  f"era five from {M_DATES[_tu[0]]} to {M_DATES[_tu[-1]]}, so both eras use updates of the same length; the last two "
  "months of data are too short for a window. A method's previous list is its own list from the preceding model, "
  "so lists are chained over the five updates, starting with η = α = 0 at the first model of each era. Retrain "
  "stability compares two runs of the updated model with disjoint seeds.")
P("A score-blending baseline tests whether the same stability can be obtained by mixing the two models instead. For "
  "each user it blends the consensus scores of the old and the updated model, as shown in Eq. (4).")
EQ("z_{α}(u, i) = (1 − α) · z_upd(u, i) + α · z_old(u, i)", num=4)
P("Where z_upd and z_old are the consensus scores of Eq. (1) from the updated and the old model and α ∈ [0, 1) is "
  "the weight of the old model. The 100 best unseen movies by z_{α} form the candidate pool, and CP re-ranks them "
  "with weight λ, so α = 0 gives plain CP. Movies and users the old model does not know keep the updated score. "
  "Unlike SAPR, score blending does not use the previous list itself.")
P("Two published re-rankers are compared on the same candidates. Chi-Square calibrated popularity (CP-χ²) "
  "⟦yalcin2025⟧ replaces the JS penalty with the Chi-Square divergence and weights relevance against calibration, "
  "as shown in Eq. (5).")
EQ("S_{χ}(i) = (1 − λ_{χ}) · r(i) − λ_{χ} · Σ_c (s_c − q_c)² / s_c", num=5)
P("Where λ_{χ} ∈ [0, 1] is the trade-off weight, q is the H/M/T share of L ∪ {i}, and s = 0.99 p_u + 0.01/3 is the "
  "user profile with a 1% uniform smoothing, added because the source does not say how a zero share is handled. "
  "The list is built greedily as for SAPR, whereas the source outlines a swap search. Dynamic user-oriented "
  "re-ranking (DUoR) ⟦gulsoy2025duor⟧ divides movies into a head set H, the movies with the first 20% of ratings, and "
  "a tail set T of all others, and measures each user's popularity inclination using Eq. (6).")
EQ("Pop_u = |E_u ∩ H| / |E_u|", num=6)
P("Where E_u is the set of movies u rated above u's own mean rating. DUoR places the best candidate first and then, "
  "at each position, takes the best remaining tail (head) candidate while the head share of the list is above "
  "(below) Pop_u. When the share equals Pop_u or the needed set is exhausted, cases the source leaves open, the best "
  "remaining candidate is taken. DUoR has no tunable parameter, and this implementation reproduces the worked "
  "example of the source.")
from sapr import config as _C  # noqa: E402
from sapr.popgroups import HEAD_SHARE as _HS, TAIL_SHARE as _TS  # noqa: E402
_g = lambda xs: "{" + ", ".join(f"{x:g}" for x in xs) + "}"  # noqa: E731
P("Table 3 lists the model settings and the grids searched on the validation updates.")
TABLE(["Parameter", "Value", "Description"],
      [["ALS rank", f"{MU.RANK}", "Latent factors per ALS member"],
       ["ALS regularisation", f"{MU.REG:g}", "Regularisation parameter of each member"],
       ["ALS iterations", f"{_C.ALS_ITERS}", "Alternating least squares sweeps per member"],
       ["ALS members", "3", "Members with different seeds, averaged into the consensus (Eq. (1))"],
       ["Candidate pool |C|", f"{_C.M}", "Unrated movies with the highest consensus score"],
       ["List length K", f"{_C.K}", "Movies recommended to each user"],
       ["Positive rating", f"≥ {_C.POS_THRESHOLD:g}", "Rating counted as positive feedback and as relevant"],
       ["Minimum positives", f"{_C.MIN_POS}", "Below this, the calibration term is skipped"],
       ["Popularity groups", f"{_HS:.0%} / {_TS - _HS:.0%} / {1 - _TS:.0%}", "Shares of all ratings in head, mid and tail"],
       ["λ (SAPR, CP, blending)", _g(MU.LAMS), "Calibration weight, Eq. (2)"],
       ["η (SAPR, continuity)", _g(MU.ETAS), "Continuity bonus, Eq. (2)"],
       ["α (score blending)", _g(MU.ALPHAS), "Weight of the old model's score, Eq. (4)"],
       ["λ_{χ} (CP-χ²)", _g(MA.LAM_CHI), "Relevance–calibration trade-off, Eq. (5)"],
       ["Accuracy floors", f"{MU.FLOOR:.0%} and {MU.FLOOR_STRICT:.0%}", "Minimum NDCG@10 relative to the consensus"],
       ["Calibration cut", f"≥ {1 - MU.CAL_CUT:.0%} less", "Miscalibration reduction required of SAPR and blending"],
       ["Update interval", "6 months", "Time between model cutoffs"],
       ["Repeats", "3", "Test repetitions with fresh seeds"],
       ["Bootstrap resamples", f"{_C.N_BOOT:,}", "User-level resampling for 95% confidence intervals"]],
      "Model settings and validation grids.", widths=[1.65, 1.85, 2.77], size=8, sub=True)
P("Settings were chosen on the validation era by rules fixed in a protocol committed before the full validation "
  "grid and any test-era model. SAPR and score blending share one rule: NDCG@10 at least 97% of the consensus and at least 40% less miscalibration, then the highest "
  "update stability, each averaged over the five updates. The same rule at a 98% floor gives a stricter pair, "
  "reported as SAPR98 and blending98. For comparisons at matched accuracy, CP and CP-χ² take the lowest "
  "miscalibration and continuity-only re-ranking "
  "the highest update stability at each of the 97% and 98% floors; SAPR0, SAPR with η = 0, isolates the continuity "
  f"term. Settings at the same floor count as matched when their test NDCG@10 values differ by less than "
  f"{MATCH_MARGIN:g} percentage points of the consensus. The matched settings, the published re-rankers and the "
  "new-release measures were added in an amendment to the protocol after the first test results had been seen, "
  "but all their settings were chosen on validation; they are marked † in Tables 4 and 5. "
  f"Continuity-only re-ranking picked η = {SELM['cont_eta']:g} at the 97% floor and CP λ = {SELA['cp97_lam']:g}, the "
  "largest values tried. Per-user paired differences are pooled over updates and repeats, averaged per user and "
  "resampled by user for 95% confidence "
  "intervals; a difference is significant only if its interval excludes zero and all repeats agree in sign, and no "
  f"correction is made for the {CIA.comparison.nunique()} comparisons. The single long update of the original split "
  "is kept as a secondary test (Section 4.3).")

# ---------------------------------------------------------------- 4 RESULTS AND DISCUSSION
H1("4  RESULTS AND DISCUSSION")
P("In this section, we describe the experimental setup and the evaluation metrics, compare SAPR with the baselines "
  "and with two published re-rankers at matched accuracy, examine how quickly new releases enter the lists, and "
  "report the ablation study and the computational analysis.")
H2("4.1  Experimental setup")
c = PREP["counts"]
P("The MovieLens 25M dataset contains 25,000,095 ratings (0.5–5 stars) of 59,047 movies by 162,541 users from "
  "1995 to 2019, each with userId, movieId, rating and timestamp; no invalid or duplicated records were found, and "
  "popularity is long-tailed (the top 1% of movies receive about 48% of all ratings). The chronological split gives "
  f"{c['train']['ratings']:,} training, {c['val']['ratings']:,} validation and {c['test']['ratings']:,} test "
  "ratings. Over the five chained test updates "
  f"{nm_users:,} users were evaluated at least once ({nm_per_upd.min():,}–{nm_per_upd.max():,} per update), "
  f"{nm_ret:,} of them as returning users with a previous list; the validation era had {SELM['n_users']:,} users. "
  f"The secondary single long update evaluated {len(PH_V.users):,} users in validation and {len(PH_T.users):,} in "
  f"the test ({n_ret_t:,} returning).")
_java = ENV['java'].split(chr(34))[1] if chr(34) in ENV['java'] else '17'
P(f"Spark runs in local mode on all {ENV['cpu_count']} cores for data preparation and ALS training; NumPy and "
  f"pandas on the driver compute the re-ranking, metrics and bootstrap. Hardware and software: an Apple M-series laptop ({ENV['cpu_count']} cores, {ENV['ram_gb']:.0f} GB "
  f"RAM, macOS), Python {ENV['python']}, Java {_java}, NumPy {ENV['numpy']}, pandas {ENV['pandas']} and Matplotlib "
  f"{ENV['matplotlib']}. The minimum requirement is 8 GB of RAM, four cores and 3 GB of disk space. All evidence "
  "was single-node; cluster execution was not tested.", lead="Implementation. ")
H2("4.2  Evaluation metrics")
P("Accuracy is NDCG@10 and Recall@10 (relevant: held-out ratings ≥ 4). Miscalibration is JS(p_u, q_u) between the "
  "user's profile and the list's H/M/T distribution. Update stability is Jaccard@10 and rank-biased overlap (RBO, "
  "p = 0.9) ⟦webber2010⟧ between a "
  "returning user's old and updated lists; retrain stability is Jaccard@10 between two runs of the updated model "
  "with disjoint seeds. "
  "Unnecessary (useful) churn is the share of slots filled after the update by a new movie that is not (is) "
  "relevant ⟦milanifard2016⟧. Retrain stability is the seed-robustness sense of stability "
  "⟦damico2022,oh2024finest⟧. Update stability and churn are the change-between-versions sense ⟦milanifard2016⟧. Calibration stability is the JS divergence between a user's old and updated "
  "list distributions. Chi-Square miscalibration, the divergence of Eq. (5) between s and the list's H/M/T share, is "
  "also reported so that CP-χ² is judged on its own measure. The new-release share is the fraction of a list made of "
  "movies released, by the year in the MovieLens title, in the calendar year of the update or the year before. Entry "
  "delay takes each new release that a method without its update-aware term shows a returning user (SAPR0 for SAPR "
  "and score blending, the consensus for continuity-only re-ranking), excluding movies already in the user's previous "
  "list, and records when the method first shows it: at the same update, one update (six months) later, later "
  "still, or not before the test era ends. Higher values are better for accuracy, update and retrain stability and "
  "RBO; lower values are better for miscalibration, unnecessary churn and calibration stability.")
H2("4.3  Comparison with baselines")
_ok = GM.miscal <= MU.CAL_CUT * gm_b1.miscal
_blend_best = GM[(GM.cand == "blend") & _ok].upd_jaccard.max()
P(f"Figure 2(a) is a sensitivity analysis on the validation updates: it plots accuracy against update stability "
  "for every setting of λ, η and α with at least 40% less miscalibration than the consensus. At every accuracy level the SAPR family reached higher update stability than the blending family; no "
  f"blending setting that passed the calibration cut exceeded {_blend_best:.3f}, even with α = 0.9. Table 4 gives "
  "the frozen test results. Its first five rows are reference and ablation settings without an accuracy floor; the "
  "other rows are grouped by the 97% and 98% floors used for the matched comparison, and arrows mark whether higher "
  "or lower values are better.")
FIGURE(FIGM / "fig_multi.png", "Chained six-monthly updates. (a) Sensitivity analysis on validation: accuracy "
       "against update stability for every λ, η and α setting with at least 40% less miscalibration than the consensus; lines are the best "
       "stability reachable at each accuracy level, large circles the settings selected at the 98% and 97% floors. "
       "(b) Test update stability at each of the five updates, mean of three repeats.", width=6.27)
_rows = [("", "B0", "ALS (single model)"), ("", "B1", "ALS consensus"),
         ("", "B2", f"CP on single model (λ = {SELM['cp_single_lam']:g})"), ("", "A1", "SAPR without consensus"),
         ("", "SAPR0", f"SAPR0, no continuity (λ = {SELM['sapr_lam']:g}) †"),
         ("97%", "SAPR", f"SAPR (λ = {SELM['sapr_lam']:g}, η = {SELM['sapr_eta']:g})"),
         ("", "B5", f"Score blending (λ = {SELM['b5_lam']:g}, α = {SELM['b5_alpha']:g})"),
         ("", "CP97", f"CP (λ = {SELA['cp97_lam']:g}) †"),
         ("", "CHI97", f"CP-χ² (λ_{{χ}} = {SELA['chi97_lam']:g}) †"),
         ("", "B4", f"Continuity only (η = {SELM['cont_eta']:g})"),
         ("98%", "SAPR98", f"SAPR98 (λ = {SELM['sapr98_lam']:g}, η = {SELM['sapr98_eta']:g})"),
         ("", "B5_98", f"Blending98 (λ = {SELM['b5_98_lam']:g}, α = {SELM['b5_98_alpha']:g})"),
         ("", "B3", f"CP (λ = {SELM['cp_cons_lam']:g})"),
         ("", "CHI98", f"CP-χ² (λ_{{χ}} = {SELA['chi98_lam']:g}) †"),
         ("", "CONT98", f"Continuity only (η = {SELA['cont98_eta']:g}) †"),
         ("None", "DUOR", "DUoR (no parameter) †")]
TABLE(["Floor", "Method", "NDCG@10 (%) ↑", "Miscal. JS ↓", "Miscal. χ² ↓", "Upd. Jacc. ↑", "Upd. RBO ↑",
       "Retr. Jacc. ↑", "Unn. churn ↓", "New rel. (%)"],
      [[f, lab, f"{npct(m):.1f}", f"{va(m, 'miscal'):.3f}", f"{va(m, 'miscal_chi'):.3f}",
        f"{va(m, 'upd_jaccard'):.3f}", f"{va(m, 'upd_rbo'):.3f}", f"{va(m, 'retrain_jaccard'):.3f}",
        f"{va(m, 'churn_unnec'):.3f}", f"{100 * va(m, 'new_share'):.2f}"] for f, m, lab in _rows],
      f"Test results over five chained six-monthly updates, mean of three repeats. NDCG@10 is a percentage of the "
      f"consensus ({va('B1', 'ndcg'):.4f}); ↑ higher is better, ↓ lower is better; † marks settings added by "
      "the protocol amendment.",
      widths=[0.38, 1.6, 0.66, 0.48, 0.48, 0.47, 0.47, 0.48, 0.47, 0.5], size=7.5, sub=True)
P(f"Calibration alone traded stability for calibration: CP on the consensus lowered miscalibration from "
  f"{va('B1', 'miscal'):.3f} to {va('B3', 'miscal'):.3f} but also update stability from "
  f"{va('B1', 'upd_jaccard'):.3f} to {va('B3', 'upd_jaccard'):.3f}, in every update (Table 5). Against score "
  f"blending tuned under the same rule, SAPR was more stable in all five updates ({va('SAPR', 'upd_jaccard'):.3f} "
  f"against {va('B5', 'upd_jaccard'):.3f}) at matched accuracy, with a higher top-weighted overlap (RBO "
  f"{va('SAPR', 'upd_rbo'):.3f} against {va('B5', 'upd_rbo'):.3f}, and {va('B1', 'upd_rbo'):.3f} for the consensus). "
  "Part of this gain holds by construction, because η rewards exactly the movies that update Jaccard counts, "
  "whereas blending never sees the previous list. Blending was slightly better calibrated and more stable between "
  "retrains, because the old model's scores damp the differences between seeds. SAPR's NDCG@10 was "
  f"{abs(pct(va('SAPR', 'ndcg'), va('B1', 'ndcg'))):.1f}% below the consensus, most of it the cost of calibration "
  f"({pct(va('B3', 'ndcg'), va('B1', 'ndcg')):.1f}% for CP), and Recall@10 stayed between "
  f"{SA['recall'].min():.3f} and {SA['recall'].max():.3f} for all settings. Figure 2(b) shows the same ordering in "
  f"every update, with SAPR's update stability between {sapr_upd_range['min']:.3f} and {sapr_upd_range['max']:.3f}.")
P(f"On the single long update of the original split (about {gap_test:.1f} years between the old and the updated "
  f"model), CP also lowered update stability ({v('B1', 'upd_jaccard'):.3f} to {v('B3', 'upd_jaccard'):.3f}) and "
  f"SAPR raised it to {v('SAPR', 'upd_jaccard'):.3f}, but RBO only returned to the uncalibrated level "
  f"({v('SAPR', 'upd_rbo'):.3f} against {v('B1', 'upd_rbo'):.3f}) and the 98% rule selected η = 0, that is, "
  "standard calibrated re-ranking.", lead="Single long update. ")
H2("4.4  Comparative analysis")
assert cia("SAPR98-CHI98", "miscal")["mean"] < 0 and cia("SAPR98-CHI98", "miscal_chi")["mean"] > 0
assert cia("SAPR98-CHI98", "miscal").significant and cia("SAPR98-CHI98", "miscal_chi").significant
assert va("CONT98", "miscal") > 0.9 * va("B1", "miscal") and va("B4", "miscal") > 0.9 * va("B1", "miscal")
assert abs(npct("DUOR") - npct("SAPR98")) < MATCH_MARGIN
assert va("B5", "retrain_jaccard") == SA.retrain_jaccard.max(), "text: blending has the highest retrain stability"
assert va("SAPR", "miscal") > max(va("CP97", "miscal"), va("CHI97", "miscal"))
P(f"In this subsection, we compare SAPR with each family of methods at matched accuracy (Table 4); within each "
  f"floor the test NDCG@10 values lie within {MATCH_MARGIN:g} percentage points of each other, and no paired "
  "accuracy difference was significant. Calibration-only re-rankers calibrate best but do not protect stability: "
  f"at the 97% floor CP and CP-χ² reached an update stability of {va('CP97', 'upd_jaccard'):.3f} and "
  f"{va('CHI97', 'upd_jaccard'):.3f} against {va('SAPR', 'upd_jaccard'):.3f} for SAPR, lower in all five updates, "
  f"while their miscalibration ({va('CP97', 'miscal'):.3f} and {va('CHI97', 'miscal'):.3f}) was below SAPR's "
  f"({va('SAPR', 'miscal'):.3f}) on the JS and the Chi-Square measure alike. DUoR, which has no parameter and "
  f"targets a head/tail split rather than the three-group profile, came within "
  f"{abs(npct('DUOR') - npct('SAPR98')):.1f} points of SAPR98's accuracy but reduced miscalibration only to "
  f"{va('DUOR', 'miscal'):.3f} and was less stable after updates "
  f"({cia('SAPR98-DUOR', 'upd_jaccard')['mean']:+.3f} for SAPR98) and between retrains. Score blending, which mixes "
  f"the old and updated models, had the highest retrain stability ({va('B5', 'retrain_jaccard'):.3f}) but raised "
  f"update stability only to {va('B5', 'upd_jaccard'):.3f}, against {va('B1', 'upd_jaccard'):.3f} for the "
  "consensus. Continuity-only re-ranking was the most stable at both floors but left lists about as miscalibrated "
  "as the consensus. SAPR combines what these families do separately: at the 98% floor it was more stable than CP "
  f"({cia('SAPR98-B3', 'upd_jaccard')['mean']:+.3f}) and CP-χ² ({cia('SAPR98-CHI98', 'upd_jaccard')['mean']:+.3f}), "
  f"kept a small continuity weight (η = {SELM['sapr98_eta']:g}) and was better calibrated than CP-χ² on the JS "
  "measure, though not on CP-χ²'s own. At an equal accuracy budget SAPR therefore trades some calibration for "
  "stability rather than gaining in both.")
H2("4.5  New releases and retained movies")
P(f"Continuity holds back some new releases. New releases filled {100 * va('SAPR', 'new_share'):.2f}% of SAPR's "
  f"list slots against {100 * va('SAPR0', 'new_share'):.2f}% for SAPR0, {new_drop:.0f}% fewer in all five updates, "
  f"although still more than score blending ({100 * va('B5', 'new_share'):.2f}%) or the consensus "
  f"({100 * va('B1', 'new_share'):.2f}%). Of the new releases that SAPR0 recommended to a returning user, SAPR "
  f"recommended {DELAY['SAPR']['same']:.0f}% at the same update, {DELAY['SAPR']['one']:.0f}% one update later and "
  f"{DELAY['SAPR']['later']:.0f}% later still; {DELAY['SAPR']['never']:.0f}% were not recommended before the era "
  "ended, a share that includes releases first offered at the last update. Score blending recommended only "
  f"{DELAY['B5']['same']:.0f}% of the same releases at once, and continuity-only re-ranking "
  f"{DELAY['B4']['same']:.0f}% of the consensus's. Against SAPR0, SAPR gained "
  f"{cia('SAPR-SAPR0', 'upd_jaccard')['mean']:.3f} update stability for "
  f"{abs(pct(va('SAPR', 'ndcg'), va('SAPR0', 'ndcg'))):.1f}% NDCG@10, and the movies it kept from the previous list "
  f"were relevant in {100 * _kd.loc['SAPR', 'kept_hit']:.1f}% of cases, against "
  f"{100 * _kd.loc['SAPR0', 'kept_hit']:.1f}% for those SAPR0 kept, so the retained movies are slightly less "
  "relevant but not stale.")
H2("4.6  Ablation study")
_us = {m: va(m, "churn_useful") / (va(m, "churn_useful") + va(m, "churn_unnec")) for m in SA.index}
_tab4 = (("SAPR-B5", "SAPR − score blending"), ("SAPR-CP97", "SAPR − CP (97%) †"),
         ("SAPR-CHI97", "SAPR − CP-χ² (97%) †"), ("SAPR98-DUOR", "SAPR98 − DUoR †"),
         ("SAPR-SAPR0", "SAPR − SAPR0 (no η) †"), ("SAPR-B4", "SAPR − continuity only (no λ)"),
         ("SAPR-A1", "SAPR − single model"), ("B3-B1", "CP − consensus"))
min_same_sign4 = int(min(cia(c, m).updates_same_sign for c, _ in _tab4
                         for m in ("ndcg", "miscal", "upd_jaccard", "retrain_jaccard") if cia(c, m).significant))
assert all(cia(c, "upd_jaccard").updates_same_sign == len(UPD_M) for c, _ in _tab4)
P(f"After each update, ALS replaced {10 * (va('B0', 'churn_unnec') + va('B0', 'churn_useful')):.1f} of ten movies "
  f"per returning user, score blending {10 * (va('B5', 'churn_unnec') + va('B5', 'churn_useful')):.1f} and SAPR "
  f"{10 * (va('SAPR', 'churn_unnec') + va('SAPR', 'churn_useful')):.1f}; for every method only "
  f"{min(_us.values()):.0%}–{max(_us.values()):.0%} of the changed slots held a relevant movie, so unnecessary churn "
  f"mostly tracks how often lists change. SAPR's popularity mix shifted less than CP's (calibration stability "
  f"{va('SAPR', 'cal_stab'):.4f} against {va('B3', 'cal_stab'):.4f}), and its retrain stability "
  f"({va('SAPR', 'retrain_jaccard'):.3f}) stayed at the consensus level, far above single-model ALS "
  f"({va('B0', 'retrain_jaccard'):.3f}). Each row of Table 5 is a paired difference, the first method minus the "
  "second, so a positive Δ Upd. Jacc. means the first method is more stable and a negative Δ Miscal. means it is "
  "better calibrated. Table 5 isolates the components: without the continuity term SAPR loses "
  f"{cia('SAPR-SAPR0', 'upd_jaccard')['mean']:.3f} update stability, without the calibration term it forgoes a "
  f"{abs(cia('SAPR-B4', 'miscal')['mean']):.3f} calibration gain, and without the consensus it loses "
  f"{cia('SAPR-A1', 'retrain_jaccard')['mean']:.3f} retrain stability. Every significant difference in Table 5 kept "
  f"its sign in at least {min_same_sign4} of the five updates.")
rows = []
for comp, lab in _tab4:
    rows.append([lab] + [cisa(comp, m, 3 if m != "ndcg" else 4).replace(" [", " [")
                         + (" *" if cia(comp, m).significant else "")
                         for m in ("ndcg", "miscal", "upd_jaccard", "retrain_jaccard")])
TABLE(["Comparison", "Δ NDCG@10", "Δ Miscal.", "Δ Upd. Jacc.", "Δ Retr. Jacc."], rows,
      "Paired differences over the five test updates with 95% user-level bootstrap CIs (* significant: the interval "
      "excludes 0 and all three repeats agree; † from the protocol amendment).",
      widths=[1.28, 1.45, 1.18, 1.18, 1.18], size=7.5)
H2("4.7  Computational analysis")
P(f"Spark preparation grew close to linearly from {t1c:.0f} s at 1 million to {t25c:.0f} s at 25 million ratings "
  f"(peak memory {mem25:.1f} GB), and each implicit ALS member trained in about {fit_mean:.0f} s. Re-ranking takes "
  f"{rr_sapr:.3f} ms per user for SAPR against {rr_cp:.3f} ms for CP, so the continuity term adds almost nothing "
  "to serving; training time across data sizes was not measured for implicit ALS.")

# ---------------------------------------------------------------- 5 CONCLUSION
H1("5  CONCLUSION")
_stab = [va(m, "upd_jaccard") for m in ("CP97", "CHI97", "B5")]
CONCLUSION = (
    "This study presented SAPR, a post-processing re-ranker that combines relevance, popularity calibration and a "
    "continuity bonus for the movies the previous model recommended. Experimental results on MovieLens 25M over five "
    "chained six-monthly updates showed that standard calibration makes lists less stable and that SAPR restores "
    "stability without retraining. With settings frozen on validation, SAPR reduced miscalibration by "
    f"{abs(pct(va('SAPR', 'miscal'), va('B1', 'miscal'))):.0f}% relative to the consensus and reached an update "
    f"stability of {va('SAPR', 'upd_jaccard'):.3f}, against {min(_stab):.3f}–{max(_stab):.3f} for CP, Chi-Square CP "
    "and score blending at matched accuracy, re-ranking in under a millisecond per user. The result is a "
    "trade-off: part of the gain is built into the continuity term, CP and Chi-Square CP stayed better calibrated, "
    f"score blending was more stable between retrains, and SAPR recommended {new_drop:.0f}% fewer new releases than "
    "without continuity. Continuity paid off mainly when 2–3% of accuracy could be spent: at the stricter 98% floor "
    "the single long update selected standard calibrated re-ranking and the six-monthly updates only a small "
    f"continuity weight (η = {SELM['sapr98_eta']:g}). The evidence is limited to one dataset, one model family and "
    "offline evaluation. Potential future enhancements include a continuity bonus that decays with a movie's age, "
    "daily refreshes, other datasets and user studies of perceived stability.")
assert 150 <= len(CONCLUSION.split()) <= 200, f"conclusion has {len(CONCLUSION.split())} words"
P(CONCLUSION)

# ---------------------------------------------------------------- REFERENCES
CITE_RE = re.compile(r"⟦([^⟧]+)⟧")


def _fmt(nums):
    """IEEE style: [3], [5]–[8], [12]."""
    nums, out, i = sorted(set(nums)), [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"[{nums[i]}]–[{nums[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in nums[i:j + 1]))
        i = j + 1
    return ", ".join(out)


def resolve_citations():
    """Number references by first appearance from the Introduction on; front-matter-only keys come last."""
    ts = list(doc.element.body.iter(qn("w:t")))
    order, started = {}, False
    for t in ts:
        started = started or (t.text or "").strip() == "1  INTRODUCTION"
        if started:
            for m in CITE_RE.finditer(t.text or ""):
                for k in m.group(1).split(","):
                    assert k in REFDB, f"unknown citation key {k}"
                    order.setdefault(k, len(order) + 1)
    for t in ts:
        for m in CITE_RE.finditer(t.text or ""):
            for k in m.group(1).split(","):
                assert k in REFDB, f"unknown citation key {k}"
                order.setdefault(k, len(order) + 1)
        if t.text and "⟦" in t.text:
            t.text = CITE_RE.sub(lambda m: _fmt([order[k] for k in m.group(1).split(",")]), t.text)
    return order


H1("REFERENCES")
REFDB = {
    'steck2018':
        'H. Steck, “Calibrated recommendations,” in Proc. 12th ACM Conf. Recommender Systems (RecSys), 2018, pp. 154–162. doi: 10.1145/3240323.3240372',
    'abdollahpouri2021':
        'H. Abdollahpouri, M. Mansoury, R. Burke, B. Mobasher, and E. Malthouse, “User-centered evaluation of popularity bias in recommender systems,” in Proc. 29th ACM Conf. User Modeling, Adaptation and Personalization (UMAP), 2021, pp. 119–129. doi: 10.1145/3450613.3456821',
    'klimashevskaia2024survey':
        'A. Klimashevskaia, D. Jannach, M. Elahi, and C. Trattner, “A survey on popularity bias in recommender systems,” User Modeling and User-Adapted Interaction, vol. 34, no. 5, pp. 1777–1834, 2024. doi: 10.1007/s11257-024-09406-0',
    'klimashevskaia2023field':
        'A. Klimashevskaia, M. Elahi, D. Jannach, L. Skjærven, A. Tessem, and C. Trattner, “Evaluating the effects of calibrated popularity bias mitigation: A field study,” in Proc. 17th ACM Conf. Recommender Systems (RecSys), 2023, pp. 1084–1089. doi: 10.1145/3604915.3610637',
    'yalcin2025':
        'E. Yalçın, “Calibrated popularity re-ranking with alternative divergence measures for popularity bias mitigation,” Eskişehir Technical Univ. J. Science and Technology A, vol. 26, no. 3, pp. 260–278, 2025. doi: 10.18038/estubtda.1678307',
    'gulsoy2025duor':
        'M. Gulsoy, E. Yalcin, Y. Tacli, and A. Bilge, “DUoR: Dynamic user-oriented re-ranking calibration strategy for popularity bias treatment of recommendation algorithms,” Int. J. Human-Computer Studies, vol. 203, Art. no. 103578, 2025. doi: 10.1016/j.ijhcs.2025.103578',
    'schirmer2026':
        'M. Schirmer, A. Thielmann, P. Schwöbel, T. Martynec, G. Di Benedetto, B. London, and Y. Stein, “Aligning recommendations with user popularity preferences,” in Proc. 2026 ACM Conf. Fairness, Accountability, and Transparency (FAccT), 2026, pp. 4773–4793. doi: 10.1145/3805689.3806483',
    'dasilva2025tist':
        'D. C. da Silva, D. Jannach, and F. A. Durão, “Considering time and feature entropy in calibrated recommendations,” ACM Trans. Intelligent Systems and Technology, vol. 16, no. 3, Art. no. 62, 2025. doi: 10.1145/3716858',
    'gulsoy2025equirate':
        'M. Gulsoy, E. Yalcin, and A. Bilge, “EquiRate: Balanced rating injection approach for popularity bias mitigation in recommender systems,” PeerJ Computer Science, vol. 11, e3055, 2025. doi: 10.7717/peerj-cs.3055',
    'zhang2026apdcl':
        'Y. Zhang, J. Fan, and Y. Liu, “Adaptive popularity-debiased contrastive learning for long-tail recommendation: Diagnosing failure mechanisms and bridging the accuracy-diversity gap,” J. King Saud University Computer and Information Sciences, vol. 38, no. 6, Art. no. 596, 2026. doi: 10.1007/s44443-026-01012-x',
    'cai2026gsda':
        'M. Cai, L. Chen, Y. Wang, Z. Cheng, M. Zhang, and M. Wang, “Graph-structured driven dual adaptation for mitigating popularity bias,” IEEE Trans. Knowledge and Data Engineering, vol. 38, no. 2, pp. 1129–1143, 2026. doi: 10.1109/TKDE.2025.3638343',
    'liu2026cdsrec':
        'A.-A. Liu, Y. Zhao, X. Wen, R. Chang, and W. Nie, “Causal disentanglement for tackling popularity bias in sequential recommendation,” IEEE Trans. Artificial Intelligence, vol. 7, no. 1, pp. 426–438, 2026. doi: 10.1109/TAI.2025.3575554',
    'coppolillo2025drift':
        'E. Coppolillo, S. Mungari, E. Ritacco, F. Fabbri, M. Minici, F. Bonchi, and G. Manco, “Algorithmic drift: A simulation framework to study the effects of recommender systems on user preferences,” Information Processing & Management, vol. 62, no. 4, Art. no. 104125, 2025. doi: 10.1016/j.ipm.2025.104125',
    'zoralioglu2026':
        'Y. Zoralioglu and E. Yalcin, “Dynamic feedback loops in recommender systems: Analyzing fairness, popularity bias, and user group disparities,” J. Intelligent Information Systems, vol. 64, no. 5, pp. 2091–2119, 2026. doi: 10.1007/s10844-026-01025-y',
    'kowald2025':
        'D. Kowald, “Investigating popularity bias amplification in recommender systems employed in the entertainment domain,” in Proc. 4th European Workshop on Algorithmic Fairness, PMLR, vol. 294, pp. 410–416, 2025. https://proceedings.mlr.press/v294/kowald25a.html',
    'liao2024decl':
        'J. Liao, W. Zhou, F. Luo, and J. Wen, “Enhancing disentanglement of popularity bias for recommendation with triplet contrastive learning,” IEEE Trans. Services Computing, vol. 17, no. 3, pp. 921–933, 2024. doi: 10.1109/TSC.2024.3378925',
    'oh2024finest':
        'S. Oh, B. Ustun, J. McAuley, and S. Kumar, “FINEST: Stabilizing recommendations by rank-preserving fine-tuning,” ACM Trans. Knowledge Discovery from Data, vol. 18, no. 9, pp. 1–22, 2024. doi: 10.1145/3695256',
    'lavoura2026':
        'M. J. Lavoura, R. Jungnickel, and J. Vinagre, “Measuring the stability and plasticity of recommender systems,” in Proc. 34th ACM Conf. User Modeling, Adaptation and Personalization (UMAP), 2026, pp. 513–516. doi: 10.1145/3774935.3812707',
    'oh2022ranklist':
        'S. Oh, B. Ustun, J. McAuley, and S. Kumar, “Rank list sensitivity of recommender systems to interaction perturbations,” in Proc. 31st ACM Int. Conf. Information and Knowledge Management (CIKM), 2022, pp. 1584–1594. doi: 10.1145/3511808.3557425',
    'damico2022':
        "E. D'Amico, G. Gabbolini, C. Bernardis, and P. Cremonesi, “Analyzing and improving stability of matrix factorization for recommender systems,” J. Intelligent Information Systems, vol. 58, no. 2, pp. 255–285, 2022. doi: 10.1007/s10844-021-00686-1",
    'adomavicius2012':
        'G. Adomavicius and J. Zhang, “Stability of recommendation algorithms,” ACM Trans. Information Systems, vol. 30, no. 4, pp. 1–31, 2012. doi: 10.1145/2382438.2382442',
    'adomavicius2015':
        'G. Adomavicius and J. Zhang, “Improving stability of recommender systems: A meta-algorithmic approach,” IEEE Trans. Knowledge and Data Engineering, vol. 27, no. 6, pp. 1573–1587, 2015. doi: 10.1109/TKDE.2014.2384502',
    'milanifard2016':
        'M. Milani Fard, Q. Cormier, K. Canini, and M. Gupta, “Launch and iterate: Reducing prediction churn,” in Advances in Neural Information Processing Systems (NeurIPS), 2016. https://papers.nips.cc/paper/6053-launch-and-iterate-reducing-prediction-churn',
    'lathia2010':
        'N. Lathia, S. Hailes, L. Capra, and X. Amatriain, “Temporal diversity in recommender systems,” in Proc. 33rd Int. ACM SIGIR Conf., 2010, pp. 210–217. doi: 10.1145/1835449.1835486',
    'hu2008':
        'Y. Hu, Y. Koren, and C. Volinsky, “Collaborative filtering for implicit feedback datasets,” in Proc. 8th IEEE Int. Conf. Data Mining (ICDM), 2008, pp. 263–272. doi: 10.1109/ICDM.2008.22',
    'webber2010':
        'W. Webber, A. Moffat, and J. Zobel, “A similarity measure for indefinite rankings,” ACM Trans. Information Systems, vol. 28, no. 4, pp. 1–38, 2010. doi: 10.1145/1852102.1852106',
    'movielens25m':
        'GroupLens Research, “MovieLens 25M dataset,” University of Minnesota, 2019. [Online]. Available: https://grouplens.org/datasets/movielens/25m/',
    'harper2015':
        'F. M. Harper and J. A. Konstan, “The MovieLens datasets: History and context,” ACM Trans. Interactive Intelligent Systems, vol. 5, no. 4, pp. 1–19, 2015. doi: 10.1145/2827872',
    'zaharia2016':
        'M. Zaharia et al., “Apache Spark: A unified engine for big data processing,” Communications of the ACM, vol. 59, no. 11, pp. 56–65, 2016. doi: 10.1145/2934664',
    'lin2024':
        'K. Lin, M. Mansoury, F. Eskandanian, M. Sabouri, and B. Mobasher, “Beyond static calibration: The impact of user preference dynamics on calibrated recommendation,” in Adjunct Proc. 32nd ACM UMAP, 2024, pp. 86–91. doi: 10.1145/3631700.3664869',
    'abdollahpouri2023mcf':
        'H. Abdollahpouri, Z. Nazari, A. Gain, C. Gibson, M. Dimakopoulou, J. Anderton, B. Carterette, M. Lalmas, and T. Jebara, “Calibrated recommendations as a minimum-cost flow problem,” in Proc. 16th ACM Int. Conf. Web Search and Data Mining (WSDM), 2023, pp. 571–579. doi: 10.1145/3539597.3570402',
    'mansoury2020':
        'M. Mansoury, H. Abdollahpouri, M. Pechenizkiy, B. Mobasher, and R. Burke, “Feedback loop and bias amplification in recommender systems,” in Proc. 29th ACM CIKM, 2020. doi: 10.1145/3340531.3412152',
    'jugovac2017':
        'M. Jugovac, D. Jannach, and L. Lerche, “Efficient optimization of multiple recommendation quality factors according to individual user tendencies,” Expert Systems with Applications, vol. 81, pp. 321–331, 2017. doi: 10.1016/j.eswa.2017.03.055',
    'kaya2019':
        'M. Kaya and D. Bridge, “A comparison of calibrated and intent-aware recommendations,” in Proc. 13th ACM Conf. Recommender Systems (RecSys), 2019, pp. 151–159. doi: 10.1145/3298689.3347045',
    'abdollahpouri2019':
        'H. Abdollahpouri, R. Burke, and B. Mobasher, “Managing popularity bias in recommender systems with personalized re-ranking,” in Proc. 32nd Int. FLAIRS Conf., 2019, pp. 413–418. arXiv:1901.07555',
    'carbonell1998':
        'J. Carbonell and J. Goldstein, “The use of MMR, diversity-based reranking for reordering documents and producing summaries,” in Proc. 21st Int. ACM SIGIR Conf., 1998, pp. 335–336. doi: 10.1145/290941.291025',
    'jiang2022':
        'H. Jiang, H. Narasimhan, D. Bahri, A. Cotter, and A. Rostamizadeh, “Churn reduction via distillation,” in Proc. Int. Conf. Learning Representations (ICLR), 2022. arXiv:2106.02654',
    'dasilva2025eswa':
        'D. C. da Silva and F. A. Durão, “Benchmarking fairness measures for calibrated recommendation systems on movies domain,” Expert Systems with Applications, vol. 269, Art. no. 126380, 2025. doi: 10.1016/j.eswa.2025.126380',
    'li2026dualpop':
        'Z. Li, Y. Chi, Y. Shi, J. Wang, Z. Chen, and H. Li, “DualPop: User popularity preference-aware debiasing recommendation,” ACM Trans. Knowledge Discovery from Data, vol. 20, no. 9, pp. 1–19, 2026. doi: 10.1145/3833876',
    'daniil2024':
        'S. Daniil, M. Cuper, C. C. S. Liem, J. van Ossenbruggen, and L. Hollink, “Reproducing popularity bias in recommendation: The effect of evaluation strategies,” ACM Trans. Recommender Systems, vol. 2, no. 1, pp. 1–39, 2024. doi: 10.1145/3637066',
}
def check_sentence_end_citations():
    """Introduction and Literature Review: every citation must end its sentence (professor's rule)."""
    inside, bad = False, []
    for para in doc.paragraphs:
        t = para.text.strip()
        if t == "1  INTRODUCTION":
            inside = True
        elif inside and t.startswith("3  "):
            break
        if inside:
            bad += [m.group(0) for m in re.finditer(r"⟦[^⟧]+⟧(?!\.)", t)]
    assert not bad, f"citations not at the end of a sentence: {bad}"


check_sentence_end_citations()
CITED = resolve_citations()
for key, n in sorted(CITED.items(), key=lambda kv: kv[1]):
    rp = P(f"[{n}] {REFDB[key]}", align=WD_ALIGN_PARAGRAPH.LEFT, sub=False)
    rp.paragraph_format.left_indent = Inches(0.4)
    rp.paragraph_format.first_line_indent = Inches(-0.4)
    rp.paragraph_format.line_spacing = 1.0
    rp.paragraph_format.space_after = Pt(0)



# ---------------------------------------------------------------- fill the table of contents
_pages = json.loads(TOC_JSON.read_text()) if TOC_JSON.exists() else {}
_norm = lambda t: " ".join(t.split())  # noqa: E731
_heads = [(q.text, 0 if q.style.name == "Heading 1" else 1) for q in doc.paragraphs
          if q.style.name in ("Heading 1", "Heading 2") and q.text.strip()]
_entries = []
for _text, _lvl in _heads:
    ep = TOC_MARK.insert_paragraph_before()
    pf = ep.paragraph_format
    pf.left_indent = Inches(0.35 * _lvl)
    pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(3), 1.0
    pf.tab_stops.add_tab_stop(Inches(6.27), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    _entries.append((ep, _text, _lvl))
for k, (ep, _text, _lvl) in enumerate(_entries):
    if k == 0:
        fld_begin(ep, 'TOC \\o "1-2" \\h \\z \\u')
    set_font(ep.add_run(f"{_text}\t{_pages.get(_norm(_text), '')}"), 12, bold=_lvl == 0)
    if k == len(_entries) - 1:
        fld_end(ep)
TOC_MARK._p.getparent().remove(TOC_MARK._p)
# ask Word to refresh fields (contents page numbers) when the file is opened
_upd = OxmlElement("w:updateFields")
_upd.set(qn("w:val"), "true")
_after = {"hdrShapeDefaults", "footnotePr", "endnotePr", "compat", "docVars", "rsids", "mathPr", "attachedSchema",
          "themeFontLang", "clrSchemeMapping", "doNotIncludeSubdocsInStats", "doNotAutoCompressPictures",
          "forceUpgrade", "captions", "readModeInkLockDown", "smartTagType", "schemaLibrary", "shapeDefaults",
          "doNotEmbedSmartTags", "decimalSymbol", "listSeparator"}
_nxt = next((e for e in doc.settings.element if e.tag.split("}")[-1] in _after), None)
if _nxt is not None:
    _nxt.addprevious(_upd)  # schema order: updateFields precedes these elements
else:
    doc.settings.element.append(_upd)
_missing = [t for t, _ in _heads if _norm(t) not in _pages]
if _missing:
    print(f"contents: {len(_missing)} headings without a page number; run scripts/paper_toc_pages.py and rebuild")

doc.save(DST)
print(f"wrote {DST.name}: {fig_n[0]} figures, {tab_n[0]} tables, {len(CITED)} references")
print("not cited (left out):", ", ".join(k for k in REFDB if k not in CITED) or "none")
