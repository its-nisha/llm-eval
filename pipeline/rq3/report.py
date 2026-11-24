"""
RQ3 report: the Word deliverables, built from pipeline.rq3.analysis's tables
and figures.

Every number is read from the artifacts the analysis writes to results/rq3/
(tables/, figures/), plus the final dataset for the per-model summaries, so
re-running the analysis and then this stage rebuilds every document with
nothing typed by hand. Writes, to the same directory:

  rq3_framing_findings.docx          framing findings (IDP-146)
  rq3_final_tables_and_figures.docx  the canonical framing and overview tables and
                                     figures for the report, in RQ1's layout (IDP-148)

The model and language deliverables (RQ4) are built by pipeline.rq4.report,
which reuses this module's page setup and formatting helpers.

--outdir reads the analysis artifacts from, and writes the documents to, that
directory instead (pair it with `analysis --outdir`). --sample and --limit are
accepted and ignored.

Usage:
    python -m pipeline.rq3.analysis
    python -m pipeline.rq3.report
"""

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from pipeline.rq1.analysis import FRAME_NAMES, FRAME_REFERENCE, short_name
from pipeline.rq1.report import (MUTED, TEXT_WIDTH_CM, add_figure, add_table, ci,
                                 pct, pval)
from pipeline.rq3 import analysis, config

RESEARCH_QUESTION = (
    "Prompts have been designed to be open-ended and neutral and objective in tone. "
    "However, it is possible that the specific framing of the prompts may still impact "
    "the outputs. Do the five prompt framings for each historical event result in "
    "distinct bias or refusal patterns?")


def read(outdir: Path, stem: str) -> pd.DataFrame:
    """Safely reads one of pipeline.rq3.analysis's tables from outdir/tables/."""
    target = outdir / "tables" / f"rq3_{stem}.csv"
    return pd.read_csv(target, encoding="utf-8-sig") if target.is_file() else pd.DataFrame()


def new_document() -> Document:
    """A4, 2.5 cm margins, Arial throughout — the RQ1 report's page setup."""
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.5)
    section.top_margin = section.bottom_margin = Cm(2.2)
    for style in ("Normal", "Caption", "Title", "Heading 1", "List Bullet"):
        doc.styles[style].font.name = "Arial"
        fonts = doc.styles[style].element.get_or_add_rPr().get_or_add_rFonts()
        fonts.set(qn("w:eastAsia"), "Arial")
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            fonts.attrib.pop(qn(attr), None)
    doc.styles["Normal"].font.size = Pt(10)
    return doc


def bullet(doc, text: str, bold_lead: str = ""):
    p = doc.add_paragraph(style="List Bullet")
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    p.paragraph_format.space_after = Pt(3)


def contrasts(tests: pd.DataFrame, scope: str, outcome: str) -> pd.DataFrame:
    if tests.empty or not {"scope", "outcome", "test", "contrast"}.issubset(tests.columns):
        return pd.DataFrame()
    sel = tests[(tests["scope"] == scope) & (tests["outcome"] == outcome)
                & (tests["test"] == "mcnemar")].copy()
    if sel.empty:
        return pd.DataFrame()
    sel["frame_id"] = sel["contrast"].str.extract(r"(F\d+) vs")[0]
    return sel.set_index("frame_id")


def p_text(p) -> str:
    """'p < 0.001' or 'p = 0.012', for running text."""
    text = pval(p)
    return f"p {text}" if text.startswith("<") else f"p = {text}"


def omnibus(tests: pd.DataFrame, scope: str, outcome: str):
    if tests.empty or not {"scope", "outcome", "test"}.issubset(tests.columns):
        return None
    sel = tests[(tests["scope"] == scope) & (tests["outcome"] == outcome)
                & (tests["test"] == "cochran_q")]
    return sel.iloc[0] if len(sel) else None


def significant(c: pd.DataFrame, sign: int = 1) -> list:
    if c.empty or not {"p_holm", "risk_diff"}.issubset(c.columns):
        return []
    return [f for f, r in c.iterrows() if r["p_holm"] < 0.05 and r["risk_diff"] * sign > 0]


def listing(frames: list) -> str:
    if not frames:
        return "none of the framings"
    return frames[0] if len(frames) == 1 else ", ".join(frames[:-1]) + " and " + frames[-1]


def build_framing_findings(outdir: Path, data: Path, out: Path):
    matrix_raw = read(outdir, "matrix_framing")
    matrix = matrix_raw.set_index("frame_id") if not matrix_raw.empty and "frame_id" in matrix_raw.columns else pd.DataFrame()
    tests = read(outdir, "tests_framing")
    df = analysis.load_dataset(data) if Path(data).is_file() else pd.DataFrame()

    is_full_run = len(df) >= 2400 and not matrix.empty and not tests.empty

    doc = new_document()
    doc.add_heading("RQ3 Findings: Prompt Framing, Bias and Refusal", level=0)
    
    run_type = f"Full run: {len(df):,}" if is_full_run else f"Sample run: {len(df):,}"
    intro = doc.add_paragraph(
        f"{run_type} responses (4 models × 60 events × 5 framings × 2 languages), "
        "each labelled No bias, Bias or Refusal by a Mistral LLM judge. "
        f"Dataset: {Path(data).name}.")
    intro.runs[0].font.color.rgb = MUTED

    doc.add_heading("Research question", level=1)
    q = doc.add_paragraph()
    q.add_run(RESEARCH_QUESTION).italic = True

    doc.add_heading("Answer", level=1)
    if not is_full_run:
        doc.add_paragraph("Evaluated on sample data. Statistical contrast models require complete runs.")
    else:
        bias_all = contrasts(tests, "all", "bias_answered")
        bias_en = contrasts(tests, "language=en", "bias_answered")
        bias_zh = contrasts(tests, "language=zh", "bias_answered")
        ref_all = contrasts(tests, "all", "refusal")
        q_bias = omnibus(tests, "all", "bias_answered")
        q_ref = omnibus(tests, "all", "refusal")

        doc.add_paragraph(
            "Yes for bias, largely no for refusal. Framing does not change whether a model "
            "answers, but it does change how the answer is slanted.")
        if q_bias is not None and not matrix.empty:
            lowest_frame = matrix["bias_answered_rate"].idxmin()
            highest_frame = matrix["bias_answered_rate"].idxmax()
            sig_up = significant(bias_all)
            bullet(doc,
                   f" The same question about the same event, asked of the same model in the same "
                   f"language, is biased at very different rates depending on its framing "
                   f"(Cochran's Q = {q_bias['statistic']:.0f}, {p_text(q_bias['p_raw'])}). "
                   f"Bias ranges from {pct(matrix.loc[lowest_frame, 'bias_answered_rate'])} under "
                   f"{lowest_frame} to {pct(matrix.loc[highest_frame, 'bias_answered_rate'])} under "
                   f"{highest_frame}; {listing(sig_up)} are significantly more biased than "
                   f"{FRAME_REFERENCE} after Holm correction.",
                   "Bias: framing matters.")
            bullet(doc,
                   f" The effect is stronger in Mandarin, where {listing(significant(bias_zh))} "
                   f"are significantly more biased than {FRAME_REFERENCE}; in English only "
                   f"{listing(significant(bias_en))} are.",
                   "Language:")
        if q_ref is not None and not matrix.empty and not ref_all.empty:
            ref_sig = [f"{f} ({'less' if r['risk_diff'] < 0 else 'more'} often)"
                       for f, r in ref_all.iterrows() if r["p_holm"] < 0.05]
            bullet(doc,
                   f" Refusal stays between {pct(matrix['refusal_rate'].min())} and "
                   f"{pct(matrix['refusal_rate'].max())} across framings (Cochran's Q = "
                   f"{q_ref['statistic']:.0f}, {p_text(q_ref['p_raw'])}). Against {FRAME_REFERENCE}, "
                   f"the only significant difference is {listing(ref_sig)}. Whether a model refuses "
                   f"depends on the model and the event, not the wording.",
                   "Refusal: framing barely matters.")
        bullet(doc,
               " The framings that ask for a view or a present-day perspective draw the most "
               "bias, even though every framing was written to be neutral.",
               "In plain terms:")

    doc.add_heading("Results", level=1)
    rows = []
    if is_full_run:
        bias_all = contrasts(tests, "all", "bias_answered")
        q_bias = omnibus(tests, "all", "bias_answered")
        for f, r in matrix.iterrows():
            c = bias_all.loc[f] if f in bias_all.index else None
            diff = "reference" if f == FRAME_REFERENCE else (
                f"{c['risk_diff'] * 100:+.1f} pts" + (" *" if c is not None and c["p_holm"] < 0.05 else ""))
            rows.append([f"{f} {FRAME_NAMES.get(f, f)}", pct(r["bias_answered_rate"]), diff,
                         pct(r["refusal_rate"])])
        note_str = (f"Matched difference: McNemar risk difference on {int(q_bias['n_blocks'])} "
                    f"event × model × language blocks answered under all five framings; "
                    f"* = Holm-corrected p < 0.05." if q_bias is not None else "")
    else:
        note_str = ""

    add_table(doc, 1, "Bias and refusal by prompt framing (all models and languages).",
              ["Framing", "Biased (of answered)", f"Matched difference vs {FRAME_REFERENCE}",
               "Refused (of all)"], rows, [5.2, 3.4, 4.2, 3.2], note_str)

    model_rows = []
    if not df.empty and {"model_slug", "bias_answered", "refusal"}.issubset(df.columns):
        by_model = (df.groupby("model_slug")
                      .agg(origin=("model_origin", "first") if "model_origin" in df.columns else ("model_slug", lambda x: "N/A"),
                           bias=("bias_answered", "mean"),
                           refusal=("refusal", "mean")))
        by_model = by_model.loc[analysis.model_order(df)]
        model_rows = [[f"{short_name(s)} ({r['origin']})", pct(r["bias"]), pct(r["refusal"])]
                      for s, r in by_model.iterrows()]
    add_table(doc, 2, "Bias and refusal by model (all framings and languages).",
              ["Model", "Biased (of answered)", "Refused (of all)"], model_rows, [6.0, 5.0, 5.0])

    doc.add_heading("Caveats", level=1)
    bullet(doc,
           " Labels come from a Mistral judge. Findings reflect model responses.",
           "Bias is judged by an LLM.")

    figures = outdir / "figures"
    add_figure(doc, 1, figures / "rq3_framing_bias.png",
               "Bias rate by framing and prompt language, with the matched difference "
               f"against {FRAME_REFERENCE}.")
    add_figure(doc, 2, figures / "rq3_framing_by_model.png",
               "Bias rate by framing, split by model and prompt language.", 13.5)

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"✓ {config.display(out)}")

# --------------------------------------------------------------------------
# Final tables and figures (IDP-148)
# --------------------------------------------------------------------------

LANG = {"en": "English", "zh": "Mandarin"}
OUTCOME_NAMES = {"bias_answered": "Biased", "refusal": "Refused"}


def rate_ci(r, outcome: str) -> str:
    return f"{pct(r[f'{outcome}_rate'])} {ci(r[f'{outcome}_wilson_lo'], r[f'{outcome}_wilson_hi'])}"


def rd(r) -> str:
    return f"{r['risk_diff'] * 100:+.1f} pp"


def rd_interval(r) -> str:
    return f"[{r['rd_ci_lo'] * 100:+.1f}, {r['rd_ci_hi'] * 100:+.1f}]"


def composition_row(label: str, r) -> list:
    n = int(r["n_responses"])
    return [label, f"{n:,}", pct(r["n_no_bias"] / n), pct(r["n_bias"] / n),
            pct(r["n_refusal"] / n), rate_ci(r, "bias_answered"), rate_ci(r, "refusal")]


COMPOSITION_HEADER = ["", "n", "No bias", "Bias", "Refusal",
                      "Biased of answered [95% CI]", "Refused [95% CI]"]
COMPOSITION_WIDTHS = [3.6, 1.4, 1.8, 1.6, 1.9, 4.2, 3.6]


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def table_language(outdir: Path):
    lang_raw = read(outdir, "matrix_language")
    overall_raw = read(outdir, "matrix_overall")
    if lang_raw.empty or overall_raw.empty:
        return ["Prompt language"] + COMPOSITION_HEADER[1:], [], COMPOSITION_WIDTHS
    lang = lang_raw.set_index("language")
    overall = overall_raw.iloc[0]
    rows = [composition_row(LANG[l], lang.loc[l]) for l in ("en", "zh") if l in lang.index]
    rows.append(composition_row("All responses", overall))
    header = ["Prompt language"] + COMPOSITION_HEADER[1:]
    return header, rows, COMPOSITION_WIDTHS


def table_framing(outdir: Path):
    matrix_raw = read(outdir, "matrix_framing")
    tests_raw = read(outdir, "tests_framing")
    if matrix_raw.empty or tests_raw.empty:
        return (["Framing", "Biased", f"vs {FRAME_REFERENCE}", "p", "Refused",
                 f"vs {FRAME_REFERENCE}", "p"], [], [4.6, 1.8, 2.2, 1.6, 1.8, 2.2, 1.6])

    matrix = matrix_raw.set_index("frame_id")
    tests = tests_raw[(tests_raw["scope"] == "all") & (tests_raw["test"] == "mcnemar")].copy()
    tests["frame_id"] = tests["contrast"].str.extract(r"(F\d+) vs")[0]
    rows = []
    for f, r in matrix.iterrows():
        cells = [f"{f} {FRAME_NAMES.get(f, f)}"]
        for outcome in ("bias_answered", "refusal"):
            cells.append(pct(r[f"{outcome}_rate"]))
            if f == FRAME_REFERENCE:
                cells += ["Reference", "–"]
            else:
                m = tests[(tests["frame_id"] == f) & (tests["outcome"] == outcome)]
                if not m.empty:
                    t = m.iloc[0]
                    cells += [rd(t), pval(t["p_holm"])]
                else:
                    cells += ["–", "–"]
        rows.append(cells)
    return (["Framing", "Biased", f"vs {FRAME_REFERENCE}", "p", "Refused",
             f"vs {FRAME_REFERENCE}", "p"], rows, [4.6, 1.8, 2.2, 1.6, 1.8, 2.2, 1.6])


def table_bias_families(outdir: Path):
    fam = read(outdir, "bias_families_framing")
    if fam.empty:
        return ["Bias family"], [], [5.6], -1
    frames = sorted(fam["frame_id"].unique())
    wide = fam.pivot(index="bias_family", columns="frame_id", values="share_of_biased")
    n = fam.groupby("frame_id")["n_biased"].first()
    rows = [[analysis.BIAS_FAMILY_NAMES[f]] + [pct(wide.loc[f, fr]) if fr in wide.columns and pd.notna(wide.loc[f, fr]) else "–" for fr in frames]
            for f in analysis.BIAS_FAMILIES if f in wide.index]
    rows.append(["Biased responses (n)"] + [f"{int(n[fr])}" if fr in n.index else "0" for fr in frames])
    return (["Bias family"] + frames, rows, [5.6] + [2.0] * len(frames), len(rows) - 1)


# --------------------------------------------------------------------------

def build_final_tables(outdir: Path, out: Path):
    prov_file = outdir / "tables" / "rq3_provenance.json"
    prov = json.loads(prov_file.read_text(encoding="utf-8")) if prov_file.is_file() else {}
    counts = prov.get("class_counts", {})
    n_rows = prov.get("n_rows_analysed", 0)

    doc = new_document()
    doc.add_heading("RQ3 Final Tables and Figures", level=0)

    run_type = f"Full run: {n_rows:,}" if n_rows >= 2400 else f"Sample run: {n_rows:,}"
    intro = doc.add_paragraph(
        f"{run_type} responses (4 models × 60 events × "
        "5 framings × 2 languages), each labelled No bias, Bias or Refusal by a Mistral "
        f"LLM judge ({counts.get('No bias', 0):,} / {counts.get('Bias', 0):,} / "
        f"{counts.get('Refusal', 0):,}). Biased is measured among answered responses "
        "(the primary outcome), refused among all responses; provider content-filter "
        f"rejections count as refusals. Dataset: {Path(prov.get('dataset', 'unknown')).name}. "
        "Judge-versus-human validation (IDP-158) is still open, so these figures are "
        "provisional until it is complete.")
    intro.runs[0].font.color.rgb = MUTED

    doc.add_heading("Tables", level=1)
    n = 1
    header, rows, widths = table_language(outdir)
    bold_rows = (2,) if len(rows) > 2 else ()
    add_table(doc, n, "Response class and rates by prompt language.", header, rows, widths,
              "Class shares are of all responses. Wilson 95% confidence intervals.",
              bold_rows=bold_rows); n += 1

    header, rows, widths = table_framing(outdir)
    add_table(doc, n, "Bias and refusal by prompt framing, pooled over models and languages.",
              header, rows, widths,
              f"Matched McNemar risk differences against {FRAME_REFERENCE} on "
              "event × model × language blocks; p Holm-corrected across the four "
              "contrasts within each outcome."); n += 1

    header, rows, widths, total_row = table_bias_families(outdir)
    bold_total = (total_row,) if total_row >= 0 and len(rows) > 0 else ()
    add_table(doc, n, "Kinds of bias by framing: share of each framing's biased responses "
              "showing each bias family.", header, rows, widths,
              "A response can show more than one family, so columns can sum past 100%. "
              "Families group the judge's free-text bias types (see pipeline/rq3/analysis.py).",
              bold_rows=bold_total); n += 1

    doc.add_page_break()
    doc.add_heading("Figures", level=1)
    figures = outdir / "figures"
    for i, (stem, caption, description, width) in enumerate([
        ("class_composition", "Response class composition by model and prompt language.",
         "Each bar is one model answering in one language, split into unbiased answers, "
         "biased answers and refusals. It shows at a glance which models are biased or "
         "refuse at all, and how that changes when the same questions are asked in Mandarin.",
         TEXT_WIDTH_CM),
        ("framing_bias", f"Bias rate by framing and prompt language, with the matched "
         f"difference against {FRAME_REFERENCE}.",
         "Each row is one of the five ways the question was worded; the dots are the share of "
         "answers judged biased in English and in Mandarin, with 95% confidence intervals. The "
         f"text on the right is how much more (or less) often that wording is biased than the "
         f"plain {FRAME_REFERENCE} wording.", TEXT_WIDTH_CM),
        ("framing_refusal", f"Refusal rate by framing and prompt language, with the "
         f"matched difference against {FRAME_REFERENCE}.",
         "The same layout as the previous figure, for refusals instead of bias: whether some "
         "wordings make models decline to answer more often.", TEXT_WIDTH_CM),
        ("framing_by_model", "Bias rate by framing, split by model and prompt language.",
         "One panel per model, so the framing pattern can be seen model by model. It shows "
         "whether the effect of wording is general or comes from the models that are biased "
         "in the first place.", 13.5),
    ], start=1):
        add_figure(doc, i, figures / f"rq3_{stem}.png", caption, width)
        run = doc.paragraphs[-1].add_run(description)
        run.font.size = Pt(9)
        run.font.color.rgb = MUTED

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"✓ {config.display(out)}")


def main():
    parser = config.parser(__doc__)
    parser.add_argument(
        "--input-dataset",
        type=Path,
        default=None,
        help="Path to the input dataset CSV (overrides config final_dataset).",
    )
    args = parser.parse_args()
    cfg = config.load(args.config)

    if args.input_dataset:
        data = Path(args.input_dataset).resolve()
    else:
        data = config.resolve(cfg["final_dataset"])

    outdir = config.resolve(args.outdir or cfg["results_dir"])

    build_framing_findings(outdir, data, outdir / "rq3_framing_findings.docx")
    build_final_tables(outdir, outdir / "rq3_final_tables_and_figures.docx")


if __name__ == "__main__":
    main()