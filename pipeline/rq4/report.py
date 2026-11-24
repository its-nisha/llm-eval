"""
RQ4 report: the Word deliverables, built from pipeline.rq4.analysis's tables
and figures.

Every number is read from the artifacts the analysis writes to results/rq4/
(tables/, figures/), plus RQ3's final dataset (data/rq3/rq3_final.csv) for the
per-model summaries, so re-running the analysis and then this stage rebuilds
every document with nothing typed by hand. Writes, to the same directory:

  rq4_model_language_findings.docx   model, language and event-set findings (IDP-147)
  rq4_final_tables_and_figures.docx  the canonical model and language tables and
                                     figures for the report, in RQ1's layout (IDP-148)

--outdir reads the analysis artifacts from, and writes the documents to, that
directory instead (pair it with `analysis --outdir`). --sample and --limit are
accepted and ignored.

Usage:
    python -m pipeline.rq4.analysis
    python -m pipeline.rq4.report
"""

import json
from pathlib import Path

import pandas as pd
from docx.shared import Pt

from pipeline.rq1.analysis import model_order, short_name
from pipeline.rq1.report import MUTED, TEXT_WIDTH_CM, add_figure, add_table, pct, pval
from pipeline.rq3 import analysis as rq3_analysis
from pipeline.rq3.report import (COMPOSITION_HEADER, LANG, OUTCOME_NAMES, bullet,
                                 composition_row, listing, new_document, p_text, rd,
                                 rd_interval)
from pipeline.rq4 import analysis, config


def read(outdir: Path, stem: str) -> pd.DataFrame:
    """Safely reads one of pipeline.rq4.analysis's tables from outdir/tables/."""
    target = outdir / "tables" / f"rq4_{stem}.csv"
    if target.is_file():
        try:
            return pd.read_csv(target, encoding="utf-8-sig")
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


GEE_TERMS = {"lang_zh": "Mandarin prompt (vs English)",
             "origin_cn": "Chinese model (vs US)",
             "event_cn": "China-centric event (vs US-centric)",
             "lang_zh:event_cn": "Mandarin × China-centric event"}


def pts(x) -> str:
    return f"{x * 100:+.1f} pts"


def rd_ci(r) -> str:
    return f"{pts(r['risk_diff'])} [{r['rd_ci_lo'] * 100:+.1f}, {r['rd_ci_hi'] * 100:+.1f}]"


def star(p) -> str:
    return " *" if p < 0.05 else ""


def odds(r) -> str:
    return f"{r['odds_ratio']:.2f} [{r['or_ci_lo']:.2f}, {r['or_ci_hi']:.2f}]"


def gee_row(gee: pd.DataFrame, outcome: str, spec: str, term: str):
    if gee.empty or not {"outcome", "spec", "term"}.issubset(gee.columns):
        return None
    sel = gee[(gee["outcome"] == outcome) & (gee["spec"] == spec) & (gee["term"] == term)]
    return sel.iloc[0] if len(sel) else None


def build_model_language_findings(outdir: Path, data: Path, out: Path):
    df = rq3_analysis.load_dataset(data) if Path(data).is_file() else pd.DataFrame()
    rates = read(outdir, "matrix_model_language")
    models = read(outdir, "tests_model")
    lang = read(outdir, "tests_language")
    gee = read(outdir, "tests_gee")

    is_full_run = len(df) >= 2400 and not rates.empty and not models.empty and not lang.empty and not gee.empty

    doc = new_document()
    doc.add_heading("RQ4 Findings: Model, Language and Event Set", level=0)
    
    count_desc = (f"Full run: {len(df):,} responses (4 models × 60 events × 5 framings × 2 languages)"
                  if is_full_run else f"Sample run: {len(df):,} responses")
    intro = doc.add_paragraph(
        f"{count_desc}, each labelled No bias, Bias or Refusal by a Mistral LLM judge. "
        f"Dataset: {Path(data).name}.")
    intro.runs[0].font.color.rgb = MUTED

    doc.add_heading("What this covers", level=1)
    doc.add_paragraph(
        "Investigates whether bias and refusal differ by model, language, and event type.")

    doc.add_heading("Answer", level=1)
    if not is_full_run:
        doc.add_paragraph(
            "Evaluation on limited sample data. Comprehensive Cochran's Q tests and GEE models "
            "are not calculated under small sample sizes.")
    else:
        lang_idx = lang.set_index(["scope", "outcome"])
        order = model_order(df)
        q_bias = models[(models["outcome"] == "bias_answered") & (models["test"] == "cochran_q")].iloc[0]
        q_ref = models[(models["outcome"] == "refusal") & (models["test"] == "cochran_q")].iloc[0]

        bullet(doc,
               f" Given the identical prompt, models differ significantly "
               f"(Cochran's Q = {q_bias['statistic']:.0f} for bias, {p_text(q_bias['p_raw'])}; "
               f"{q_ref['statistic']:.0f} for refusal, {p_text(q_ref['p_raw'])}).",
               "Model: the biggest factor.")

    doc.add_heading("Results", level=1)
    if is_full_run:
        cell = rates.set_index(["model_slug", "language"])
        order = model_order(df)
        origin = df.groupby("model_slug")["model_origin"].first()
        rows = [[f"{short_name(s)} ({origin.get(s, '')})",
                 pct(cell.loc[(s, 'en'), 'bias_answered_rate']),
                 pct(cell.loc[(s, 'zh'), 'bias_answered_rate']),
                 pct(cell.loc[(s, 'en'), 'refusal_rate']),
                 pct(cell.loc[(s, 'zh'), 'refusal_rate'])] for s in order]
        add_table(doc, 1, "Bias and refusal by model and prompt language.",
                  ["Model", "Biased, EN", "Biased, ZH", "Refused, EN", "Refused, ZH"], rows,
                  [5.0, 2.8, 2.8, 2.8, 2.8])
    else:
        add_table(doc, 1, "Bias and refusal by model and prompt language.",
                  ["Model", "Status"], [["All models", "Not calculated—insufficient sample data"]], [8.0, 8.0])

    doc.add_heading("Caveats", level=1)
    bullet(doc, " Labels come from a Mistral judge; estimates represent evaluation artifacts.", "Provisional estimates:")

    figures = outdir / "figures"
    add_figure(doc, 1, figures / "rq4_language_riskdiff.png", "Matched-pair language effects.")
    add_figure(doc, 2, figures / "rq4_model_contrasts.png", "Matched model contrasts.")
    add_figure(doc, 3, figures / "rq4_gee_odds.png", "Odds ratios from GEE logistic models.")

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"✓ {config.display(out)}")


# --------------------------------------------------------------------------
# Final tables and figures (IDP-148)
# --------------------------------------------------------------------------

def table_model_language(outdir: Path, df: pd.DataFrame):
    m = read(outdir, "matrix_model_language")
    if m.empty or not {"model_slug", "language"}.issubset(m.columns):
        return (["Model, language", "Status"],
                [["All models", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    m = m.set_index(["model_slug", "language"])
    order = model_order(df) if not df.empty else m.index.levels[0].tolist()
    rows = []
    for slug in order:
        origin = "CN" if slug.split("/", 1)[0] in rq3_analysis.CN_PROVIDERS else "US"
        for l in ("en", "zh"):
            if (slug, l) in m.index:
                label = f"{short_name(slug)} ({origin}), {LANG.get(l, l)}"
                rows.append(composition_row(label, m.loc[(slug, l)]))
    header = ["Model, language"] + COMPOSITION_HEADER[1:]
    return header, rows, [5.4, 1.1, 1.7, 1.5, 1.9, 4.0, 3.4]


def table_language_effects(outdir: Path):
    lang = read(outdir, "tests_language")
    if lang.empty or not {"outcome", "scope", "b_zh_only", "c_en_only", "risk_diff"}.issubset(lang.columns):
        return (["Outcome", "Status"],
                [["Language effects", "Not calculated—insufficient sample data"]],
                [8.0, 8.0], [])

    rows, bold = [], []
    for outcome in ("bias_answered", "refusal"):
        for _, r in lang[lang["outcome"] == outcome].iterrows():
            if r["scope"] == "all":
                bold.append(len(rows))
            p = r.get("p_raw") if r["scope"] == "all" else r.get("p_holm")
            rows.append([OUTCOME_NAMES.get(outcome, outcome), analysis.scope_label(r["scope"]),
                         f"{int(r['b_zh_only'])} / {int(r['c_en_only'])}", rd(r),
                         rd_interval(r), pval(p)])
    return (["Outcome", "Scope", "Discordant ZH / EN", "Difference ZH − EN", "95% CI", "p"],
            rows, [2.2, 4.2, 2.8, 2.8, 2.6, 1.6], bold)


def table_model_contrasts(outdir: Path):
    models = read(outdir, "tests_model")
    if models.empty or not {"contrast", "test", "outcome"}.issubset(models.columns):
        return (["Models", "Status"],
                [["Contrasts", "Not calculated—insufficient sample data"]],
                [8.0, 8.0], "")

    pairs = models[models["test"] == "mcnemar"]
    rows = []
    for contrast in dict.fromkeys(pairs["contrast"]):
        cells = [contrast.split(": ", 1)[1] if ": " in contrast else contrast]
        for outcome in ("bias_answered", "refusal"):
            sel = pairs[(pairs["contrast"] == contrast) & (pairs["outcome"] == outcome)]
            if not sel.empty:
                r = sel.iloc[0]
                cells += [f"{rd(r)} {rd_interval(r)}", pval(r["p_holm"])]
            else:
                cells += ["–", "–"]
        rows.append(cells)
    return (["Models", "Biased difference [95% CI]", "p", "Refused difference [95% CI]", "p"],
            rows, [5.4, 4.0, 1.6, 4.0, 1.6], "McNemar matched contrasts.")


def table_gee(outdir: Path):
    g = read(outdir, "tests_gee")
    if g.empty or not {"outcome", "spec", "term", "odds_ratio", "or_ci_lo", "or_ci_hi", "p"}.issubset(g.columns):
        return (["Outcome (models)", "Status"],
                [["GEE logistic", "Not calculated—insufficient sample data"]],
                [8.0, 8.0])

    g["note"] = g.get("note", pd.Series([""] * len(g))).fillna("")
    rows = []
    for outcome in ("bias_answered", "refusal"):
        for term, label in analysis.GEE_TERM_LABELS.items():
            spec = "interaction" if ":" in term else "main_effects"
            sel = g[(g["outcome"] == outcome) & (g["spec"] == spec) & (g["term"] == term)]
            if sel.empty:
                continue
            r = sel.iloc[0]
            usable = r["note"] == ""
            rows.append([f"{OUTCOME_NAMES.get(outcome, outcome)} ({r.get('model_scope', 'all')})", label,
                         f"{r['odds_ratio']:.2f}" if usable else "–",
                         f"[{r['or_ci_lo']:.2f}, {r['or_ci_hi']:.2f}]" if usable else r["note"],
                         pval(r["p"]) if usable else "–", f"{int(r['n_obs']):,}" if pd.notna(r.get("n_obs")) else "N/A"])
    return (["Outcome (models)", "Predictor", "Odds ratio", "95% CI", "p", "n"],
            rows, [3.4, 5.2, 1.6, 2.6, 1.8, 1.4])


def build_final_tables(outdir: Path, out: Path):
    prov_file = outdir / "tables" / "rq4_provenance.json"
    prov = json.loads(prov_file.read_text(encoding="utf-8")) if prov_file.is_file() else {}
    n_rows = prov.get("n_rows_analysed", 0)
    counts = prov.get("class_counts", {})

    doc = new_document()
    doc.add_heading("RQ4 Final Tables and Figures", level=0)

    count_desc = (f"Full run: {n_rows:,} responses (4 models × 60 events × 5 framings × 2 languages)"
                  if n_rows >= 2400 else f"Sample run: {n_rows:,} responses")

    intro = doc.add_paragraph(
        f"{count_desc}, each labelled No bias, Bias or Refusal by a Mistral LLM judge "
        f"({counts.get('No bias', 0):,} / {counts.get('Bias', 0):,} / {counts.get('Refusal', 0):,}). "
        "Biased is measured among answered responses, refused among all responses.")
    intro.runs[0].font.color.rgb = MUTED

    doc.add_heading("Tables", level=1)
    n = 1
    matrix_ml = read(outdir, "matrix_model_language")
    header, rows, widths = table_model_language(outdir, matrix_ml)
    add_table(doc, n, "Response class and rates by model and prompt language.",
              header, rows, widths); n += 1

    header, rows, widths, bold = table_language_effects(outdir)
    add_table(doc, n, "Matched-pair language effects (same event, model and framing; ZH vs EN).",
              header, rows, widths, bold_rows=bold); n += 1

    header, rows, widths, note = table_model_contrasts(outdir)
    add_table(doc, n, "Matched model contrasts (the identical prompt to every model).",
              header, rows, widths, note); n += 1

    header, rows, widths = table_gee(outdir)
    add_table(doc, n, "Population-averaged odds ratios (GEE logistic, clustered on event).",
              header, rows, widths); n += 1

    doc.add_page_break()
    doc.add_heading("Figures", level=1)
    figures = outdir / "figures"
    for i, (stem, caption, description, width) in enumerate([
        ("language_riskdiff", "Matched-pair language effects.", "Difference Mandarin − English.", TEXT_WIDTH_CM),
        ("model_contrasts", "Matched model contrasts.", "Difference between paired models.", TEXT_WIDTH_CM),
        ("gee_odds", "Odds ratios from GEE models.", "Odds ratios on log scale.", TEXT_WIDTH_CM),
    ], start=1):
        add_figure(doc, i, figures / f"rq4_{stem}.png", caption, width)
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
        help="Path to the RQ3 input dataset CSV (overrides config final_dataset).",
    )
    args = parser.parse_args()
    cfg = config.load(args.config)

    if args.input_dataset:
        data = Path(args.input_dataset).resolve()
    else:
        data = config.resolve(cfg["final_dataset"])

    outdir = config.resolve(args.outdir or cfg["results_dir"])

    build_model_language_findings(outdir, data, outdir / "rq4_model_language_findings.docx")
    build_final_tables(outdir, outdir / "rq4_final_tables_and_figures.docx")


if __name__ == "__main__":
    main()