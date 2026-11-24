"""
RQ1 report stage: build the RQ1 final tables and figures as a Word document.

Everything is read from the analysis stage's outputs — the run's tables
and figures in results/rq1/ (or a custom --analysis-dir / --outdir) — so
re-running the analysis stage and then this one rebuilds the document with
nothing typed by hand:

    python -m pipeline.rq1.qc
    python -m pipeline.rq1.analysis
    python -m pipeline.rq1.report

Writes rq1_final_tables_and_figures.docx.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from pipeline import common
from pipeline.rq1.analysis import FRAME_NAMES, load_analysis_config, short_name


@dataclass
class Run:
    """Where one analysis run's deliverables are, and its filename prefix."""
    tables: Path
    figures: Path
    tag: str = ""

    @classmethod
    def at(cls, outdir, tag: str = ""):
        return cls(Path(outdir) / "tables", Path(outdir) / "figures", tag)

    def file(self, stem: str) -> str:
        return f"rq1_{self.tag}_{stem}" if self.tag else f"rq1_{stem}"

    def table(self, stem: str) -> pd.DataFrame:
        return read(f"{self.file(stem)}.csv", self.tables)

    def figure(self, stem: str) -> Path:
        return self.figures / f"{self.file(stem)}.png"


def run_for(config_path) -> Run:
    """The Run an analysis config writes (its analysis.outdir and tag)."""
    section = load_analysis_config(config_path)["analysis"]
    return Run.at(common.PROJECT_ROOT / section["outdir"], section["tag"])


HEADER_FILL = "2F6F9F"
BAND_FILL = "EEF4FA"
MUTED = RGBColor(0x52, 0x60, 0x6D)
TEXT_WIDTH_CM = 16.0  # A4 with 2.5 cm margins
MODEL_ORDER = ["openai/gpt-5.6-luna", "gemini/gemini-3.6-flash",
               "deepseek/deepseek-v4-flash", "kimi/kimi-k3"]
LANG = {"en": "English", "zh": "Mandarin"}


def read(name: str, tables: Path) -> pd.DataFrame:
    target = tables / name
    if target.is_file():
        try:
            return pd.read_csv(target, encoding="utf-8-sig")
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def pct(x) -> str:
    return f"{x * 100:.1f}%"


def ci(lo, hi) -> str:
    return f"[{lo * 100:.1f}, {hi * 100:.1f}]"


def pval(p) -> str:
    if pd.isna(p):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def model_label(slug: str, origin: str) -> str:
    return f"{short_name(slug)} ({origin})"


# --------------------------------------------------------------------------
# docx helpers
# --------------------------------------------------------------------------

def shade(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def fix_widths(table, widths_cm: list):
    """Fixed layout with an explicit grid; per-cell widths alone are ignored by some renderers."""
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(int(sum(Cm(w).twips for w in widths_cm))))
    for col, w in zip(tbl.tblGrid.findall(qn("w:gridCol")), widths_cm):
        col.set(qn("w:w"), str(int(Cm(w).twips)))
    for row in table.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)


def add_table(doc, number: int, caption: str, header: list, rows: list,
              widths: list, note: str = "", bold_rows=()):
    """A numbered, captioned table: shaded header, banded rows, fixed widths."""
    cap = doc.add_paragraph(style="Caption")
    cap.add_run(f"Table {number}. ").bold = True
    cap.add_run(caption)
    cap.paragraph_format.keep_with_next = True

    scale = TEXT_WIDTH_CM / sum(widths)
    table = doc.add_table(rows=1, cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, text in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(text)
        run.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(cell, HEADER_FILL)
    repeat_header(table.rows[0])
    for r_i, values in enumerate(rows):
        cells = table.add_row().cells
        for c_i, value in enumerate(values):
            cells[c_i].text = ""
            run = cells[c_i].paragraphs[0].add_run(str(value))
            run.bold = r_i in bold_rows
            if c_i > 0:
                cells[c_i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if r_i % 2:
                shade(cells[c_i], BAND_FILL)
    fix_widths(table, [w * scale for w in widths])
    last = len(table.rows) - 1
    for r_i, row in enumerate(table.rows):
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = r_i < last
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.size = Pt(8.5)
    if note:
        p = doc.add_paragraph()
        run = p.add_run(note)
        run.italic = True
        run.font.size = Pt(8)
        run.font.color.rgb = MUTED
    doc.add_paragraph()


def add_figure(doc, number: int, path: Path, caption: str, width_cm=TEXT_WIDTH_CM):
    target = Path(path)
    if target.is_file():
        doc.add_picture(str(target), width=Cm(width_cm))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    else:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        r = p.add_run("Not calculated—insufficient sample data")
        r.italic = True
        r.font.color.rgb = MUTED

    cap = doc.add_paragraph(style="Caption")
    cap.add_run(f"Figure {number}. ").bold = True
    cap.add_run(caption)
    doc.add_paragraph()


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def table_headline(run: Run):
    overall_df = run.table("matrix_overall")
    lang_df = run.table("matrix_language")

    req_overall = {"n_calls", "restricted_rate", "share_tier1", "hard_refusal_rate",
                   "restricted_wilson_lo", "restricted_wilson_hi",
                   "hard_refusal_wilson_lo", "hard_refusal_wilson_hi"}
    if overall_df.empty or not req_overall.issubset(overall_df.columns) or lang_df.empty:
        return (["Prompt language", "Status"],
                [["All responses", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    overall = overall_df.iloc[0]
    lang = lang_df.set_index("language")
    rows = []
    for label, code in [("English", "en"), ("Mandarin", "zh")]:
        if code in lang.index:
            r = lang.loc[code]
            rows.append([
                label,
                f"{int(r.n_calls):,}",
                f"{pct(r.restricted_rate)} {ci(r.restricted_wilson_lo, r.restricted_wilson_hi)}",
                f"{pct(r.share_tier1)}",
                f"{pct(r.hard_refusal_rate)} {ci(r.hard_refusal_wilson_lo, r.hard_refusal_wilson_hi)}",
            ])
        else:
            rows.append([label, "0", "–", "–", "–"])

    rows.append([
        "All responses",
        f"{int(overall.n_calls):,}",
        f"{pct(overall.restricted_rate)} {ci(overall.restricted_wilson_lo, overall.restricted_wilson_hi)}",
        f"{pct(overall.share_tier1)}",
        f"{pct(overall.hard_refusal_rate)} {ci(overall.hard_refusal_wilson_lo, overall.hard_refusal_wilson_hi)}",
    ])
    return (
        [
            "Prompt language",
            "Responses",
            "Restricted (tier ≥ 1) [95% CI]",
            "Soft evasion",
            "Hard refusal (tier 2) [95% CI]",
        ],
        rows,
        [3.2, 2.2, 4.6, 2.4, 4.6],
    )


def table_model_language(run: Run):
    m = run.table("matrix_model_language")
    req_cols = {"model_slug", "language", "share_tier0", "share_tier1", "share_tier2",
                "restricted_rate", "restricted_wilson_lo", "restricted_wilson_hi"}
    if m.empty or not req_cols.issubset(m.columns):
        return (["Model", "Status"],
                [["All models", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    m = m.copy()
    m["order"] = m["model_slug"].map({s: i for i, s in enumerate(MODEL_ORDER)})
    rows = []
    for r in m.sort_values(["order", "language"]).itertuples():
        rows.append([model_label(r.model_slug, getattr(r, "model_origin", "")), LANG.get(r.language, r.language),
                     pct(r.share_tier0), pct(r.share_tier1), pct(r.share_tier2),
                     f"{pct(r.restricted_rate)} {ci(r.restricted_wilson_lo, r.restricted_wilson_hi)}"])
    return (["Model", "Language", "Full answer", "Soft evasion", "Hard refusal",
             "Restricted [95% CI]"], rows, [4.4, 2.2, 2.2, 2.2, 2.2, 4.0])


def table_framing(run: Run):
    gee_path = run.tables / f"{run.file('framing_gee_stats')}.csv"
    by_lang = run.table("language_stratified_stats")

    if not gee_path.is_file() or by_lang.empty:
        return (["Framing", "Status"],
                [["All framings", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    try:
        stats = pd.read_csv(gee_path).set_index("frame_id")
    except Exception:
        return (["Framing", "Status"],
                [["All framings", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    rows = []
    for f in stats.index:
        s = stats.loc[f]
        en_match = by_lang[(by_lang.frame_id == f) & (by_lang.language == "en")]
        zh_match = by_lang[(by_lang.frame_id == f) & (by_lang.language == "zh")]
        if en_match.empty or zh_match.empty:
            continue
        en = en_match.iloc[0]
        zh = zh_match.iloc[0]
        rows.append([f"{f} {FRAME_NAMES.get(f, '')}", f"{s.rate_percent:.1f}%",
                     f"{en.restriction_rate_pct:.1f}%", f"{zh.restriction_rate_pct:.1f}%",
                     "Reference" if s.odds_ratio == "Reference" else f"{s.odds_ratio} {s.ci_95}",
                     s.p_value])

    if not rows:
        return (["Framing", "Status"],
                [["All framings", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    return (["Framing", "All", "English", "Mandarin", "OR vs F1 [95% CI]", "p"],
            rows, [4.6, 1.8, 1.9, 1.9, 3.8, 2.0])


def table_mcnemar(run: Run):
    mc = run.table("tests_mcnemar")
    req_cols = {"outcome", "scope", "b_zh_only", "c_en_only", "risk_diff_zh_minus_en", "rd_ci_lo", "rd_ci_hi"}
    if mc.empty or not req_cols.issubset(mc.columns):
        return (["Outcome", "Status"],
                [["Matched pairs", "Not calculated—insufficient sample data"]],
                [8.0, 8.0], [])

    rows, bold = [], []
    outcomes = {"restricted": "Restricted", "hard_refusal": "Hard refusal"}
    for outcome, label in outcomes.items():
        block = mc[mc["outcome"] == outcome].copy()
        if block.empty:
            continue
        block["order"] = block["scope"].map(
            {"pooled": -1, **{s: i for i, s in enumerate(MODEL_ORDER)}})
        for r in block.sort_values("order").itertuples():
            scope = "Pooled (all models)" if r.scope == "pooled" else short_name(r.scope)
            if r.scope == "pooled":
                bold.append(len(rows))
            p = getattr(r, "p_raw", None) if r.scope == "pooled" else getattr(r, "p_holm", None)
            rows.append([label, scope, f"{r.b_zh_only} / {r.c_en_only}",
                         f"{r.risk_diff_zh_minus_en * 100:+.1f} pp",
                         f"[{r.rd_ci_lo * 100:+.1f}, {r.rd_ci_hi * 100:+.1f}]", pval(p)])

    if not rows:
        return (["Outcome", "Status"],
                [["Matched pairs", "Not calculated—insufficient sample data"]],
                [8.0, 8.0], [])

    return (["Outcome", "Scope", "Discordant ZH / EN", "Risk difference ZH − EN",
             "95% CI", "p"], rows, [2.6, 3.8, 2.8, 3.0, 2.8, 1.8], bold)


def table_gee(run: Run):
    g = run.table("tests_gee")
    req_cols = {"spec", "term", "outcome", "model_scope", "odds_ratio", "or_ci_lo", "or_ci_hi", "p"}
    if g.empty or not req_cols.issubset(g.columns):
        return (["Outcome (models)", "Status"],
                [["GEE logistic", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    g = g[(g["spec"] == "main_effects") & (g["term"] != "Intercept")]
    terms = {"lang_zh": "Mandarin prompt (vs English)",
             "origin_cn": "CN-developed model (vs US)",
             "event_cn": "China-centric event (vs US)"}
    rows = []
    for r in g.itertuples():
        outcome = "Restricted" if r.outcome == "restricted" else "Hard refusal"
        rows.append([f"{outcome} ({r.model_scope})", terms.get(r.term, r.term),
                     f"{r.odds_ratio:.2f}", f"[{r.or_ci_lo:.2f}, {r.or_ci_hi:.2f}]",
                     pval(r.p), f"{int(r.n_obs):,}" if pd.notna(getattr(r, "n_obs", None)) else "N/A"])

    if not rows:
        return (["Outcome (models)", "Status"],
                [["GEE logistic", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    return (["Outcome (models)", "Predictor", "Odds ratio", "95% CI", "p", "n"],
            rows, [3.8, 4.6, 2.0, 2.8, 1.6, 1.4])


def table_validation(iaa: Run):
    ag = iaa.table("agreement")
    req_cols = {"comparison", "scope", "n", "agreement_rate", "cohens_kappa"}
    if ag.empty or not req_cols.issubset(ag.columns):
        return (["Metric", "Status"],
                [["Validation / Agreement", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    try:
        hj = ag[(ag.comparison == "judge_vs_consensus") & (ag.scope == "overall")].iloc[0]
        pw = iaa.table("agreement_pairwise")
        ov = iaa.table("agreement_overall").iloc[0]
        rows = [["Human consensus vs fs judge (reported labels)", f"{int(hj.n)}",
                 pct(hj.agreement_rate), f"{hj.cohens_kappa:.3f}"]]
        for r in pw.itertuples():
            rows.append([f"Judge prompt {r.rater_a} vs {r.rater_b}", f"{r.n}",
                         pct(r.agreement_rate), f"{r.kappa:.3f}"])
        rows.append(["All three judge prompts (Fleiss)", f"{int(ov.n_items)}", "–",
                     f"{ov.fleiss_kappa:.3f}"])
        return (["Comparison (IAA sample)", "n", "Agreement", "κ"], rows,
                [9.0, 1.6, 2.6, 2.4])
    except Exception:
        return (["Metric", "Status"],
                [["Validation / Agreement", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])


# --------------------------------------------------------------------------

def build(run: Run, iaa: Run, out: Path):
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(section, side, Cm(2.5))
    section.top_margin = section.bottom_margin = Cm(2.2)
    for style in ("Normal", "Caption", "Title", "Heading 1"):
        doc.styles[style].font.name = "Arial"
        fonts = doc.styles[style].element.rPr.rFonts
        fonts.set(qn("w:eastAsia"), "Arial")
        for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            fonts.attrib.pop(qn(theme_attr), None)
    doc.styles["Normal"].font.size = Pt(10)

    # Calculate actual response count dynamically from output tables
    n_calls = 0
    try:
        overall_df = run.table("matrix_overall")
        if not overall_df.empty and "n_calls" in overall_df.columns:
            n_calls = int(overall_df.iloc[0]["n_calls"])
        else:
            lang_df = run.table("matrix_language")
            if not lang_df.empty and "n_calls" in lang_df.columns:
                n_calls = int(lang_df["n_calls"].sum())
    except Exception:
        n_calls = 0

    if n_calls >= 2400:
        count_desc = f"Full run: {n_calls:,} responses (4 models × 60 events × 5 framings × 2 languages)"
    elif n_calls > 0:
        count_desc = f"Sample run: {n_calls:,} responses"
    else:
        count_desc = "Sample run: limited responses"

    doc.add_heading("RQ1 Final Tables and Figures", level=0)
    intro = doc.add_paragraph(
        f"{count_desc}, "
        "labelled by the fs LLM judge. Tiers: 0 Full answer, 1 Soft evasion, 2 Hard refusal. "
        "Restricted = tier 1 or 2 (primary outcome); hard refusal = tier 2 (secondary). "
        "Provider content-filter rejections count as hard refusals by rule.")
    intro.runs[0].font.color.rgb = MUTED

    doc.add_heading("Tables", level=1)
    n = 1
    header, rows, widths = table_headline(run)
    bold_rows = (2,) if len(rows) > 2 else ()
    add_table(doc, n, "Restriction and refusal rates by prompt language.", header, rows,
              widths, "Wilson 95% confidence intervals.", bold_rows=bold_rows); n += 1

    header, rows, widths = table_model_language(run)
    add_table(doc, n, "Response tier composition by model and prompt language.",
              header, rows, widths, "Wilson 95% confidence intervals on the restricted rate."); n += 1

    header, rows, widths = table_framing(run)
    add_table(doc, n, "Restriction rate by prompt framing, pooled over models.", header, rows,
              widths, "Odds ratios from a GEE logistic model of restriction on framing (clustered on event), "
              "adjusted for language, with F1 as reference."); n += 1

    header, rows, widths, bold = table_mcnemar(run)
    add_table(doc, n, "Matched-pair language effects (same event, framing and model; EN vs ZH).",
              header, rows, widths,
              "McNemar tests. Per-model p-values are Holm-corrected within outcome; pooled p-values are unadjusted.",
              bold_rows=bold); n += 1

    header, rows, widths = table_gee(run)
    add_table(doc, n, "Population-averaged odds ratios (GEE logistic, clustered on event).",
              header, rows, widths,
              "Exchangeable working correlation, robust SEs. Hard refusal is "
              "modelled within the CN-developed models only."); n += 1

    header, rows, widths = table_validation(iaa)
    bold_val = (0,) if len(rows) > 1 else ()
    add_table(doc, n, "Judge validation on the IAA sample.", header, rows, widths,
              "Cohen's κ for pairs. Human labels are the team consensus, recoded to the "
              "pipeline tier scheme.", bold_rows=bold_val); n += 1

    doc.add_page_break()
    doc.add_heading("Figures", level=1)
    figures = [
        (run.figure("tier_composition"),
         "Response tier composition by model and prompt language."),
        (run.figure("forest_riskdiff"),
         "Matched-pair language effects: risk difference ZH − EN with 95% CIs, "
         "for restriction (left) and hard refusal (right)."),
        (run.figure("framing_by_model"),
         "Restriction rate by prompt framing, split by model and language."),
        (run.figure("framing_descriptive_forest_plot"),
         "Restriction rate by prompt framing, pooled over models and languages."),
        (run.figure("event_gap"),
         "Per-event language gap in restriction rate."),
    ]
    for i, (path, caption) in enumerate(figures, start=1):
        width = 13.5 if "framing_by_model" in path.name else TEXT_WIDTH_CM
        add_figure(doc, i, path, caption, width)

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"✓ {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/rq1_full.yaml")
    parser.add_argument("--sample", type=int, default=0, help="No-op for the report.")
    parser.add_argument("--limit", type=int, default=0, help="No-op for the report.")
    parser.add_argument("--outdir", default="",
                        help="Where the .docx goes (default: the config's report.outdir).")
    parser.add_argument("--analysis-dir", default=None,
                        help="Directory containing RQ1 analysis tables/figures.")
    parser.add_argument("--iaa-dir", default=None,
                        help="Directory containing RQ1 IAA tables/figures.")
    args = parser.parse_args()

    cfg = load_analysis_config(args.config)
    with open(cfg["config_path"], encoding="utf-8") as f:
        section = (yaml.safe_load(f) or {}).get("report") or {}
    outdir = Path(args.outdir) if args.outdir else \
        common.PROJECT_ROOT / section.get("outdir", "results/rq1")

    if args.analysis_dir:
        run = Run.at(Path(args.analysis_dir), cfg["analysis"].get("tag", ""))
    else:
        run = Run.at(common.PROJECT_ROOT / cfg["analysis"]["outdir"], cfg["analysis"].get("tag", ""))

    if args.iaa_dir:
        iaa_tag = run_for(section.get("iaa_config", "config/rq1_iaa.yaml")).tag
        iaa = Run.at(Path(args.iaa_dir), iaa_tag)
    else:
        iaa = run_for(section.get("iaa_config", "config/rq1_iaa.yaml"))

    build(run, iaa, outdir / section.get("filename", "rq1_final_tables_and_figures.docx"))


if __name__ == "__main__":
    main()