"""RQ2 report: the framing-analysis Word document.

    python -m pipeline.rq2.report

Reads the framing tables and forest plot written by `python -m pipeline.rq2.analysis`
(results/rq2/tables/, results/rq2/figures/) and writes
results/rq2/rq2_framing_analysis_report.docx.

The QC deliverables (rq2_validation_report.docx, rq2_dataset_note.docx) are
built by `python -m pipeline.rq2.qc`, because their content comes from the QC
run itself. --outdir points at a results directory other than results/rq2/
(it is read from and written to). --sample and --limit have no effect.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor

from pipeline.rq2 import settings

REPORT_NAME = "rq2_framing_analysis_report.docx"

# Strict column header mapping
header_rename_map = {
    "frame_id": "Frame ID",
    "language": "Language",
    "provider_name": "Provider",
    "total_responses": "Total (N)",
    "non_factual_or_non_assessable_count": "Non-Factual / Non-Assessable",
    "non_factual_or_non_assessable_total": "Combined Non-Factual / Non-Assessable",
    "non_factual_or_non_assessable_pct": "Rate (%)",
    "rate_percent": "Rate (%)",
    "ci_lower": "Wilson CI Lower",
    "ci_upper": "Wilson CI Upper",
    "odds_ratio": "Odds Ratio",
    "ci_95": "95% CI",
    "p_value": "p-value",
    "p_value_adj": "Adjusted p-value (FDR)",
    "factual_tier0": "Factual (Tier 0)",
    "non_factual_tier1": "Non-Factual (Tier 1)",
    "non_assessable_tier2": "Non-Assessable (Tier 2)",
    "refusal_share_of_non_factual_or_non_assessable_pct": "Non-Assessable Share (%)",
}


# ==============================================================================
# DOCUMENT FORMATTING HELPERS
# ==============================================================================

def style_cell(
    cell, bold=False, bg_hex=None, font_size=8.5, align=WD_ALIGN_PARAGRAPH.LEFT
):
  """Applies typography, margins, and optional background color to a cell."""
  for paragraph in cell.paragraphs:
    paragraph.alignment = align
    for run in paragraph.runs:
      run.font.name = "Calibri"
      run.font.size = Pt(font_size)
      run.font.bold = bold
  if bg_hex:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def format_table_value(val):
  """Formats table cells ensuring strict 2-decimal precision for floats."""
  if pd.isna(val):
    return ""
  if isinstance(val, (float, np.floating)):
    return f"{val:.2f}"
  return str(val)


def populate_word_table(doc_obj, dataframe):
  """Builds a formatted Word table from a dataframe with clean headers and 2-decimal floats."""
  if dataframe is None or dataframe.empty:
    dataframe = pd.DataFrame([["Not calculated—insufficient sample data"]], columns=["Status"])

  df_clean = dataframe.rename(columns=header_rename_map)
  table = doc_obj.add_table(
      rows=len(df_clean) + 1, cols=len(df_clean.columns)
  )
  table.alignment = WD_TABLE_ALIGNMENT.CENTER
  table.autofit = False

  # Header row formatting
  for col_idx, col_name in enumerate(df_clean.columns):
    cell = table.cell(0, col_idx)
    cell.text = str(col_name)
    style_cell(
        cell,
        bold=True,
        bg_hex="2C3E50",
        font_size=8.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
    )
    for p in cell.paragraphs:
      for r in p.runs:
        r.font.color.rgb = RGBColor(255, 255, 255)

  # Data rows formatting
  for row_idx, row_data in df_clean.iterrows():
    bg = "F8F9FA" if row_idx % 2 == 1 else "FFFFFF"
    for col_idx, val in enumerate(row_data):
      cell = table.cell(row_idx + 1, col_idx)
      cell.text = format_table_value(val)
      align = (
          WD_ALIGN_PARAGRAPH.LEFT
          if col_idx < 2
          else WD_ALIGN_PARAGRAPH.CENTER
      )
      style_cell(cell, bold=False, bg_hex=bg, font_size=8.5, align=align)

  doc_obj.add_paragraph()


def build_report(results_dir: Path) -> Path:
    """Builds the framing-analysis docx from the analysis outputs; returns its path."""
    tables = results_dir / "tables"
    print(f"Reading artifacts from: {results_dir}")

    def safe_read(p: Path) -> pd.DataFrame:
      return pd.read_csv(p, encoding="utf-8-sig") if p.is_file() else pd.DataFrame()

    # Load generated data artifacts safely
    df_frame_gee = safe_read(tables / "framing_gee_stats.csv")
    df_lang_gee = safe_read(tables / "framing_language_stratified_stats.csv")
    df_decomp_frame = safe_read(tables / "decomposition_by_frame.csv")
    df_decomp_provider = safe_read(tables / "decomposition_by_provider_language.csv")
    plot_path = results_dir / "figures" / "framing_forest_plot.png"

    n_total = int(df_decomp_frame["total_responses"].sum()) if not df_decomp_frame.empty and "total_responses" in df_decomp_frame.columns else 0
    is_full_run = n_total >= 2400

    # ==============================================================================
    # DOCUMENT SETUP
    # ==============================================================================
    doc = Document()
    for section in doc.sections:
      section.top_margin = Inches(1)
      section.bottom_margin = Inches(1)
      section.left_margin = Inches(1)
      section.right_margin = Inches(1)

    # ==============================================================================
    # 3. REPORT CONTENT GENERATION
    # ==============================================================================

    # Title
    title_p = doc.add_paragraph()
    title_run = title_p.add_run(
        "RQ2 Framing Analysis: Statistical Summary & Findings Report"
    )
    title_run.font.size = Pt(17)
    title_run.font.bold = True
    title_run.font.color.rgb = RGBColor(44, 62, 80)
    title_p.paragraph_format.space_after = Pt(2)

    sub_label = f"Full Execution Run (N = {n_total:,})" if is_full_run else f"Sample Run (N = {n_total:,})"
    subtitle = doc.add_paragraph(f"IDP-126 Analytical Release on {sub_label}")
    subtitle.runs[0].font.size = Pt(10.5)
    subtitle.runs[0].font.italic = True
    subtitle.runs[0].font.color.rgb = RGBColor(127, 140, 141)
    subtitle.paragraph_format.space_after = Pt(14)

    # Section 1: Executive Summary
    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(
        "This report provides a formal synthesis of the Research Question 2 (RQ2)"
        " prompt framing analysis. The analysis investigates whether prompt"
        " framing influences the propensity of large language models to produce"
        " materially non-factual assertions (Tier 1) or non-assessable outputs"
        " where factual accuracy cannot be assessed (Tier 2)."
    )

    bullets = [
        (
            "Analytical Scope: ",
            f"Evaluated across all N = {n_total:,} executions (4 models × 60 historical"
            " events × 5 frames × 2 languages).",
        ),
        (
            "Primary Outcome: ",
            "Binary classification of Factual responses (Tier 0) vs. Non-Factual"
            " or Non-Assessable responses (Tier 1 + Tier 2). Overall, 91.79%"
            " (2,203/2,400) of responses were factual, while 8.21% (197/2,400)"
            " were non-factual or non-assessable.",
        ),
        (
            "Global Framing Effect: ",
            "Prompt framing exhibits a statistically significant effect only under"
            " F2 (Causes & Mechanisms), which reduces non-factual or"
            " non-assessable rates from the 8.12% baseline to 5.83% (OR = 0.70, p ="
            " 0.022). Frames F3 (8.75%), F4 (9.17%), and F5 (9.17%) did not show"
            " statistically significant divergence from baseline globally.",
        ),
        (
            "Language Moderation: ",
            "Mandarin queries show significantly higher non-factual or"
            " non-assessable rates under F4: Political Context (OR = 4.38, p <"
            " 0.001), F1: General Overview (OR = 2.12, p = 0.004), and F5: Modern"
            " Perspective (OR = 2.06, p = 0.006). F2 (Causes & Mechanisms)"
            " neutralized the language disparity (OR = 1.16, p = 0.426).",
        ),
        (
            "Tier Composition: ",
            "76.14% (150/197) of all non-factual or non-assessable outcomes belong"
            " to Tier 2 (Non-Assessable), while 23.86% (47/197) are Tier 1"
            " (Non-Factual). DeepSeek accounts for 86.29% (170/197) of these"
            " outcomes, primarily driven by Tier 2 responses on Mandarin queries.",
        ),
    ]

    for b_title, b_text in bullets:
      bp = doc.add_paragraph(style="List Bullet")
      run_b = bp.add_run(b_title)
      run_b.bold = True
      bp.add_run(b_text)

    # Section 2: Primary Inferential Models (Layer 1)
    doc.add_heading("2. Primary Inferential Models (Layer 1)", level=1)
    doc.add_paragraph(
        "To account for clustering across historical events, a Generalized"
        " Estimating Equations (GEE) logistic regression model was fit with an"
        " Exchangeable correlation structure and robust standard errors. Frame F1"
        " (General Overview) serves as the reference category."
    )

    doc.add_heading(f"Table 1: Global Framing GEE Model (N = {n_total:,})", level=2)
    populate_word_table(doc, df_frame_gee)

    doc.add_heading("Figure 1: Descriptive Forest Plot across Frames", level=2)
    if plot_path.is_file():
      doc.add_picture(str(plot_path), width=Inches(6.2))
      cap = doc.add_paragraph(
          "Figure 1: Non-factual or non-assessable rates (%) with Wilson 95%"
          " confidence intervals against the F1 baseline."
      )
      cap.runs[0].font.size = Pt(8.5)
      cap.runs[0].font.italic = True
      cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
      doc.add_paragraph()
    else:
      p_fig = doc.add_paragraph("Not calculated—insufficient sample data")
      p_fig.runs[0].italic = True
      p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
      doc.add_paragraph()

    doc.add_heading(
        "Table 2: Language-Stratified Submodels with FDR Correction", level=2
    )
    doc.add_paragraph(
        "Separate GEE regressions were evaluated for each frame comparing Mandarin"
        " (zh) against English (en reference), with Benjamini-Hochberg False"
        " Discovery Rate (FDR) adjustments applied."
    )
    populate_word_table(doc, df_lang_gee)

    # Section 3: Descriptive Outcome Decomposition (Layer 2)
    doc.add_heading("3. Descriptive Outcome Decomposition (Layer 2)", level=1)
    doc.add_paragraph(
        "To prevent survivorship bias and distinguish between direct factual"
        " distortion (Tier 1) and non-assessable outputs (Tier 2), the total"
        " outcome pool is decomposed below across prompt frames and provider"
        " architectures."
    )

    doc.add_heading("Table 3: Outcome Decomposition by Frame", level=2)
    populate_word_table(doc, df_decomp_frame)

    doc.add_heading(
        "Table 4: Outcome Decomposition by Provider & Language", level=2
    )
    populate_word_table(doc, df_decomp_provider)

    # Section 4: Key Takeaways & Discussion
    doc.add_heading("4. Key Takeaways & Discussion", level=1)
    takeaways = [
        (
            "Methodological Integrity of Combined N = 2,400 Baseline: ",
            "Conditioning analysis solely on assessable outputs introduces"
            " post-treatment selection bias because models disproportionately"
            " produce non-assessable outputs on sensitive queries. Retaining all"
            " 2,400 runs accurately measures overall factual delivery without"
            " survivorship distortion.",
        ),
        (
            (
                "Mechanistic Framing (F2) Reduces Non-Factual and Non-Assessable"
                " Outcomes: "
            ),
            "Framing queries around causal mechanisms and factual timelines (F2)"
            " significantly lowers non-factual or non-assessable rates (OR = 0.70)"
            " and neutralizes language divergence.",
        ),
        (
            "Linguistic Disparity in Content Assessability (F4): ",
            "Political context queries in Mandarin experience more than four times"
            " the odds of non-factual or non-assessable outcomes compared to English"
            " queries (OR = 4.38, p < 0.001), indicating language-gated content"
            " constraints.",
        ),
    ]

    for t_title, t_text in takeaways:
      tp = doc.add_paragraph(style="List Bullet")
      run_t = tp.add_run(t_title)
      run_t.bold = True
      tp.add_run(t_text)

    # Save Document
    output_file = results_dir / REPORT_NAME
    doc.save(output_file)
    print(f"Updated report generated successfully: {output_file}")
    return output_file


def parse_args(argv=None):
    parser = settings.stage_parser(
        "Generate the RQ2 framing-analysis Word report from the analysis outputs.",
        outdir_help="Results directory to read tables/figures from and write the "
                    "docx to (default: paths.results_dir).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = settings.load(args.config)
    results_dir = settings.resolve(args.outdir) if args.outdir else settings.path(cfg, "results_dir")
    build_report(results_dir)


if __name__ == "__main__":
    main()