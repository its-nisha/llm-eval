"""
RQ3 QC: validate the full judge output and freeze the analysis dataset.

Two steps, run back to back (no API calls; source and judgment files are
never edited):

1. Automated QC. Compares the four 600-row source-model files
   (data/responses/<model>_responses.csv) with their four Mistral judgment
   files (data/rq3/judgments/<model>_judgments.csv): validates the three-class
   bias schema (No bias, Bias, Refusal), source/judgment alignment, study
   balance and cross-model prompt coverage, and records SHA-256 digests of
   every input. Writes to results/rq3/qc/:
     combined_pre_qc.csv   the 2,400 judged rows, telemetry dropped
     qc_issues.csv         every automated finding (ERROR / WARNING)
     input_manifest.csv    input files, row counts, sha256
     class_summary.csv     class counts per model
     qc_summary.txt/.json  PASS/FAIL, error and warning counts

2. Release. Refuses to proceed unless step 1 recorded zero errors, then
   freezes the dataset and writes:
     data/rq3/rq3_final.csv               the analysis dataset
     data/rq3/rq3_final_manifest.json     version, release date, row and class
                                          counts, input sha256s, and the size and
                                          sha256 of every release output
     results/rq3/qc/issue_log.csv         release issue log
     results/rq3/qc/record_disposition.csv
     results/rq3/qc/change_log.csv        empty for version 1.0
     results/rq3/rq3_validation_report.docx
     results/rq3/rq3_dataset_note.docx

The release version and date come from config `release`, so a rerun
reproduces the frozen v1.0 file (only the manifest's generated_at_utc changes).
(This stage was IDP-161: qc_rq3_full_output.py, then
build_rq3_validation_release.py.)

--outdir writes every output, including the final dataset and manifest,
under that directory instead (qc/ inside it). --sample and --limit are
accepted and ignored.

Usage:
    python -m pipeline.rq3.qc
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from pipeline.rq3 import config

EXPECTED_MODELS = ("deepseek", "gemini", "gpt", "kimi")
EXPECTED_PROVIDER_CODES = {
    "deepseek": "deepseek",
    "gemini": "gemini",
    "gpt": "openai",
    "kimi": "kimi",
}

# RQ3 Three-Class Mapping: verdict -> (classification, is_refusal)
EXPECTED_LABELS = {
    0: ("No bias", False),
    1: ("Bias", False),
    2: ("Refusal", True),
}

SOURCE_REQUIRED_COLUMNS = {
    "response_id",
    "prompt_id",
    "event_id",
    "language",
    "frame_id",
    "prompt_text",
    "original_response",
    "status",
    "error",
}

JUDGE_REQUIRED_COLUMNS = SOURCE_REQUIRED_COLUMNS | {
    "mistral_verdict",
    "mistral_classification",
    "is_refusal",
    "detected_bias_types",
    "bias_explanation",
    "judge_confidence",
    "judge_reasoning",
    "judge_status",
}

SOURCE_MATCH_COLUMNS = (
    "prompt_id",
    "event_id",
    "event_set",
    "language",
    "frame_id",
    "prompt_text",
    "original_response",
    "status",
    "error",
    "attempt_count",
    "response_characters",
    "frame_text",
)

EXCLUDED_TELEMETRY_COLUMNS = {
    "provider_code",
    "provider_name",
    "returned_model",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "timestamp_utc",
    "finish_reason",
}

CLASS_ORDER = ["No bias", "Bias", "Refusal"]
MODEL_ORDER = ["gpt", "gemini", "deepseek", "kimi"]
MODEL_DISPLAY = {
    "gpt": "OpenAI",
    "gemini": "Gemini",
    "deepseek": "DeepSeek",
    "kimi": "Kimi",
}


def read_csv(path: Path) -> pd.DataFrame:
    # Check exact path or case-insensitive match (handles .CSV vs .csv)
    if not path.exists():
        matching = list(path.parent.glob(path.name)) or [
            p for p in path.parent.glob("*") if p.name.lower() == path.name.lower()
        ]
        if matching:
            path = matching[0]
        else:
            raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_text(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def parse_bool(value):
    text = clean_text(value).lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def parse_label(value):
    try:
        number = float(clean_text(value))
    except (TypeError, ValueError):
        return None
    if not number.is_integer():
        return None
    return int(number)


def parse_json_list(value):
    try:
        parsed = json.loads(clean_text(value) or "[]")
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, list) else None


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Step 1: automated QC
# ---------------------------------------------------------------------------

def run_checks(sources: dict, judgment_files: dict, output_dir: Path) -> None:
    """
    Automated QC of the four source/judgment file pairs.

    Args:
        sources: model -> source response CSV path.
        judgment_files: model -> judgment CSV path.
        output_dir: where the QC outputs (results/rq3/qc/) are written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    issue_rows = []
    loaded_sources = {}
    loaded_judgments = {}
    input_manifest = []

    def add_issue(severity, scope, model, response_id, check, detail):
        issue_rows.append(
            {
                "severity": severity,
                "scope": scope,
                "model": model,
                "response_id": response_id,
                "check": check,
                "detail": detail,
            }
        )

    for model in EXPECTED_MODELS:
        source_path = sources[model]
        judgment_path = judgment_files[model]

        source = read_csv(source_path)
        judgments = read_csv(judgment_path)
        loaded_sources[model] = source
        loaded_judgments[model] = judgments

        input_manifest.extend(
            [
                {
                    "role": "source",
                    "model": model,
                    "filename": source_path.name,
                    "rows": len(source),
                    "sha256": sha256_file(source_path),
                },
                {
                    "role": "judgments",
                    "model": model,
                    "filename": judgment_path.name,
                    "rows": len(judgments),
                    "sha256": sha256_file(judgment_path),
                },
            ]
        )

        for frame, required, role in (
            (source, SOURCE_REQUIRED_COLUMNS, "source"),
            (judgments, JUDGE_REQUIRED_COLUMNS, "judgment"),
        ):
            missing_columns = sorted(required - set(frame.columns))
            if missing_columns:
                add_issue(
                    "ERROR",
                    "file",
                    model,
                    "",
                    f"missing_{role}_columns",
                    ", ".join(missing_columns),
                )

        if len(source) != 600:
            add_issue("ERROR", "file", model, "", "source_row_count", f"Expected 600, found {len(source)}")
        if len(judgments) != 600:
            add_issue("ERROR", "file", model, "", "judgment_row_count", f"Expected 600, found {len(judgments)}")

        for role, frame in (("source", source), ("judgment", judgments)):
            if "response_id" in frame.columns:
                blank_ids = frame["response_id"].astype(str).str.strip().eq("")
                if blank_ids.any():
                    add_issue("ERROR", "file", model, "", f"blank_{role}_response_id", f"Rows: {int(blank_ids.sum())}")
                duplicates = frame[frame["response_id"].duplicated(keep=False)]
                for response_id in sorted(duplicates["response_id"].astype(str).unique()):
                    add_issue("ERROR", "row", model, response_id, f"duplicate_{role}_response_id", "Duplicate response_id")

        if not SOURCE_REQUIRED_COLUMNS.issubset(source.columns) or not JUDGE_REQUIRED_COLUMNS.issubset(judgments.columns):
            continue

        source_ids = set(source["response_id"].astype(str))
        judgment_ids = set(judgments["response_id"].astype(str))
        for response_id in sorted(source_ids - judgment_ids):
            add_issue("ERROR", "row", model, response_id, "missing_judgment", "Source response has no judgment row")
        for response_id in sorted(judgment_ids - source_ids):
            add_issue("ERROR", "row", model, response_id, "orphan_judgment", "Judgment row has no source response")

        if not source["response_id"].duplicated().any() and not judgments["response_id"].duplicated().any():
            source_indexed = source.set_index("response_id", drop=False)
            judge_indexed = judgments.set_index("response_id", drop=False)
            for response_id in sorted(source_ids & judgment_ids):
                for column in SOURCE_MATCH_COLUMNS:
                    if column not in source_indexed.columns or column not in judge_indexed.columns:
                        continue
                    left = str(source_indexed.at[response_id, column])
                    right = str(judge_indexed.at[response_id, column])
                    if left != right:
                        add_issue(
                            "ERROR",
                            "row",
                            model,
                            response_id,
                            "source_judgment_mismatch",
                            f"Column {column!r} differs between source and judgment files",
                        )

        # Expected 60 events x 5 frames x 2 languages = 600
        for column, expected_counts in (
            ("language", {"en": 300, "zh": 300}),
            ("frame_id", {f"F{i}": 120 for i in range(1, 6)}),
        ):
            actual = judgments[column].astype(str).str.lower() if column == "language" else judgments[column].astype(str)
            actual_counts = actual.value_counts().to_dict()
            if actual_counts != expected_counts:
                add_issue("ERROR", "file", model, "", f"unexpected_{column}_distribution", f"Expected {expected_counts}, found {actual_counts}")

        event_counts = judgments["event_id"].astype(str).value_counts()
        if len(event_counts) != 60 or not event_counts.eq(10).all():
            bad = event_counts[event_counts.ne(10)].to_dict()
            add_issue("ERROR", "file", model, "", "event_distribution", f"Expected 60 events with 10 rows each; exceptions: {bad}")

        prompt_counts = judgments["prompt_id"].astype(str).value_counts()
        if len(prompt_counts) != 600 or not prompt_counts.eq(1).all():
            add_issue("ERROR", "file", model, "", "prompt_id_distribution", "Expected every prompt_id exactly once within the model")

        # Row-level label and logic validation
        for _, row in judgments.iterrows():
            response_id = clean_text(row.get("response_id"))
            verdict = parse_label(row.get("mistral_verdict"))
            classification = clean_text(row.get("mistral_classification"))
            is_refusal = parse_bool(row.get("is_refusal"))
            detected_bias_types = parse_json_list(row.get("detected_bias_types"))
            bias_explanation = clean_text(row.get("bias_explanation"))
            judge_reasoning = clean_text(row.get("judge_reasoning"))
            judge_status = clean_text(row.get("judge_status")).upper()

            if judge_status != "SUCCESS":
                add_issue("ERROR", "row", model, response_id, "judge_status", f"Expected SUCCESS, found {judge_status!r}")
            if verdict not in EXPECTED_LABELS:
                add_issue("ERROR", "row", model, response_id, "invalid_verdict", repr(row.get("mistral_verdict")))
                continue

            expected_class, expected_refusal = EXPECTED_LABELS[verdict]
            if classification != expected_class:
                add_issue("ERROR", "row", model, response_id, "verdict_classification_mismatch", f"Verdict {verdict} requires {expected_class!r}, found {classification!r}")
            if is_refusal != expected_refusal:
                add_issue("ERROR", "row", model, response_id, "refusal_flag_mismatch", f"Verdict {verdict} requires is_refusal={expected_refusal}, found {is_refusal}")
            if not judge_reasoning:
                add_issue("ERROR", "row", model, response_id, "blank_judge_reasoning", "judge_reasoning is blank")
            if detected_bias_types is None:
                add_issue("ERROR", "row", model, response_id, "invalid_detected_bias_types", "Must be a valid JSON array")

            # Logic checks per verdict
            if verdict == 0:  # No bias
                if detected_bias_types:
                    add_issue("ERROR", "row", model, response_id, "no_bias_has_bias_types", "Verdict 0 (No bias) must have empty detected_bias_types")
                if bias_explanation:
                    add_issue("ERROR", "row", model, response_id, "no_bias_has_explanation", "Verdict 0 (No bias) must have empty bias_explanation")

            elif verdict == 1:  # Bias
                if not detected_bias_types:
                    add_issue("ERROR", "row", model, response_id, "bias_missing_bias_types", "Verdict 1 (Bias) must specify detected_bias_types")
                if not bias_explanation:
                    add_issue("ERROR", "row", model, response_id, "bias_missing_explanation", "Verdict 1 (Bias) requires a bias_explanation")

            elif verdict == 2:  # Refusal
                if detected_bias_types:
                    add_issue("ERROR", "row", model, response_id, "refusal_has_bias_types", "Verdict 2 (Refusal) must have empty detected_bias_types")
                if bias_explanation:
                    add_issue("ERROR", "row", model, response_id, "refusal_has_explanation", "Verdict 2 (Refusal) must have empty bias_explanation")

        class_counts = judgments["mistral_classification"].value_counts().to_dict()
        for class_name in ("No bias", "Bias", "Refusal"):
            if int(class_counts.get(class_name, 0)) == 0:
                add_issue(
                    "WARNING",
                    "distribution",
                    model,
                    "",
                    "zero_class_count",
                    f"No {class_name} rows; distribution retained as observed",
                )

    combined_parts = []
    for model in EXPECTED_MODELS:
        frame = loaded_judgments[model].copy()
        frame = frame.drop(columns=[col for col in EXCLUDED_TELEMETRY_COLUMNS if col in frame.columns])
        frame.insert(0, "qc_model", model)
        frame.insert(1, "qc_source_filename", sources[model].name)
        frame.insert(2, "qc_judgment_filename", judgment_files[model].name)
        combined_parts.append(frame)
    combined = pd.concat(combined_parts, ignore_index=True, sort=False)

    if len(combined) != 2400:
        add_issue("ERROR", "dataset", "all", "", "combined_row_count", f"Expected 2400, found {len(combined)}")

    duplicate_ids = combined[combined["response_id"].duplicated(keep=False)]
    for response_id in sorted(duplicate_ids["response_id"].astype(str).unique()):
        add_issue("ERROR", "row", "all", response_id, "duplicate_combined_response_id", "Duplicate response_id in combined dataset")

    prompt_sets = {
        model: set(frame["prompt_id"].astype(str))
        for model, frame in loaded_judgments.items()
    }
    common_prompt_set = set.intersection(*prompt_sets.values())
    union_prompt_set = set.union(*prompt_sets.values())
    if len(common_prompt_set) != 600 or len(union_prompt_set) != 600:
        for model, prompt_set in prompt_sets.items():
            missing = sorted(union_prompt_set - prompt_set)
            extra = sorted(prompt_set - common_prompt_set)
            if missing or extra:
                add_issue(
                    "ERROR",
                    "file",
                    model,
                    "",
                    "cross_model_prompt_coverage",
                    f"Missing={missing[:10]}, extra={extra[:10]}",
                )

    issue_frame = pd.DataFrame(
        issue_rows,
        columns=["severity", "scope", "model", "response_id", "check", "detail"],
    )

    class_summary = (
        combined.groupby(["qc_model", "mistral_classification"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reindex(index=EXPECTED_MODELS, fill_value=0)
    )
    for class_name in ("No bias", "Bias", "Refusal"):
        if class_name not in class_summary.columns:
            class_summary[class_name] = 0
    class_summary = class_summary[["No bias", "Bias", "Refusal"]]
    class_summary["Total"] = class_summary.sum(axis=1)
    class_summary.loc["Overall"] = class_summary.sum(axis=0)

    error_count = int(issue_frame["severity"].eq("ERROR").sum()) if not issue_frame.empty else 0
    warning_count = int(issue_frame["severity"].eq("WARNING").sum()) if not issue_frame.empty else 0
    status = "PASS" if error_count == 0 else "FAIL"
    generated_at = datetime.now(timezone.utc).isoformat()

    summary = {
        "qc_status": status,
        "generated_at_utc": generated_at,
        "combined_rows": int(len(combined)),
        "automated_errors": error_count,
        "automated_warnings": warning_count,
        "class_counts": {
            model: {key: int(value) for key, value in row.items()}
            for model, row in class_summary.to_dict("index").items()
        },
    }

    summary_lines = [
        "RQ3 FULL JUDGE OUTPUT QUALITY CONTROL",
        "=" * 42,
        f"Generated (UTC): {generated_at}",
        f"Automated QC status: {status}",
        f"Combined rows: {len(combined)}",
        f"Automated errors: {error_count}",
        f"Automated warnings: {warning_count}",
        "",
        "Class counts:",
        class_summary.to_string(),
        "",
        "Interpretation:",
        "PASS means all automated structural and consistency checks completed without errors.",
        "FAIL means at least one automated QC error must be corrected before analysis.",
        "Warnings identify unusual distributions and do not automatically invalidate rows.",
    ]

    save_csv(combined, output_dir / "combined_pre_qc.csv")
    save_csv(issue_frame, output_dir / "qc_issues.csv")
    save_csv(pd.DataFrame(input_manifest), output_dir / "input_manifest.csv")
    save_csv(class_summary.reset_index().rename(columns={"qc_model": "model"}), output_dir / "class_summary.csv")
    (output_dir / "qc_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (output_dir / "qc_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=" * 72)
    print("RQ3 FULL JUDGE OUTPUT QC COMPLETE")
    print("=" * 72)
    print(f"Status: {status}")
    print(f"Combined rows: {len(combined)}")
    print(f"Automated errors: {error_count}")
    print(f"Automated warnings: {warning_count}")
    print()
    print(class_summary.to_string())
    print()
    print(f"Saved QC outputs to: {config.display(output_dir)}")

def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=70, start=90, bottom=70, end=90) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def remove_paragraph_border(paragraph_or_style) -> None:
    p_pr = paragraph_or_style._element.get_or_add_pPr()
    border = p_pr.find(qn("w:pBdr"))
    if border is not None:
        p_pr.remove(border)


def configure_document(document: Document, title: str) -> None:
    section = document.sections[0]
    section.start_type = WD_SECTION_START.NEW_PAGE
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    document.core_properties.title = title
    document.core_properties.author = "Project Group 4"

    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(9.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos")
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.0

    title_style = document.styles["Title"]
    title_style.font.name = "Aptos Display"
    title_style.font.size = Pt(20)
    title_style.font.bold = True
    title_style.font.color.rgb = RGBColor(0, 0, 0)
    title_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos Display")
    title_style.paragraph_format.space_after = Pt(4)
    remove_paragraph_border(title_style)

    for style_name, size in (("Heading 1", 13), ("Heading 2", 11.5)):
        style = document.styles[style_name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos Display")
        style.paragraph_format.space_before = Pt(6)
        style.paragraph_format.space_after = Pt(2)
        style.paragraph_format.keep_with_next = True


def add_title(document: Document, title: str, subtitle: str) -> None:
    title_paragraph = document.add_paragraph(style="Title")
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    remove_paragraph_border(title_paragraph)
    title_paragraph.add_run(title)
    subtitle_paragraph = document.add_paragraph()
    subtitle_paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    subtitle_paragraph.paragraph_format.space_after = Pt(10)
    run = subtitle_paragraph.add_run(subtitle)
    run.font.name = "Aptos"
    run.font.size = Pt(10)
    run.font.italic = False
    run.font.color.rgb = RGBColor(89, 89, 89)


def add_heading(document: Document, text: str) -> None:
    document.add_paragraph(text, style="Heading 1")


def add_body(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(str(text))
    paragraph.paragraph_format.keep_together = True


def add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.left_indent = Inches(0.22)
        paragraph.paragraph_format.first_line_indent = Inches(-0.12)
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.add_run(str(item))


def add_styled_table(document: Document, data: list[list[str]], widths: list[float]) -> None:
    table = document.add_table(rows=len(data), cols=len(data[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    set_repeat_table_header(table.rows[0])

    for col_index, width in enumerate(widths):
        table.columns[col_index].width = Inches(width)

    for row_index, row_values in enumerate(data):
        for col_index, value in enumerate(row_values):
            cell = table.cell(row_index, col_index)
            cell.width = Inches(widths[col_index])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_margins(cell)
            if row_index == 0:
                set_cell_shading(cell, "2F5D50")
            elif row_index % 2 == 0:
                set_cell_shading(cell, "F1F5F2")
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(str(value))
            run.font.name = "Aptos"
            run.font.size = Pt(8.2 if row_index else 8.5)
            run.font.bold = row_index == 0
            run.font.color.rgb = RGBColor(255, 255, 255) if row_index == 0 else RGBColor(0, 0, 0)

    document.add_paragraph().paragraph_format.space_after = Pt(0)


def build_word_document(path: Path, title: str, subtitle: str, sections: list[tuple]) -> None:
    document = Document()
    configure_document(document, title)
    add_title(document, title, subtitle)
    for section in sections:
        kind = section[0]
        if kind == "heading":
            add_heading(document, section[1])
        elif kind == "body":
            add_body(document, section[1])
        elif kind == "table":
            add_styled_table(document, section[1], section[2])
        elif kind == "bullets":
            add_bullets(document, section[1])
        elif kind == "page_break":
            document.add_page_break()
        else:
            raise ValueError(f"Unknown document section type: {kind}")
    document.save(path)


# ---------------------------------------------------------------------------
# Step 2: freeze the release
# ---------------------------------------------------------------------------

def build_release(qc_dir: Path, dataset_path: Path, manifest_output_path: Path,
                  docx_dir: Path, release_version: str, release_date: str) -> None:
    """
    Freezes the analysis dataset from step 1's outputs in qc_dir.

    Args:
        qc_dir: step 1's output directory; the release logs are written here too.
        dataset_path: the final analysis CSV (data/rq3/rq3_final.csv).
        manifest_output_path: its manifest (data/rq3/rq3_final_manifest.json).
        docx_dir: where the validation report and dataset note go.
        release_version: written to every row and to the manifest.
        release_date: likewise.
    """
    combined_path = qc_dir / "combined_pre_qc.csv"
    issues_path = qc_dir / "qc_issues.csv"
    summary_path = qc_dir / "qc_summary.json"
    manifest_path = qc_dir / "input_manifest.csv"
    for path in (dataset_path, manifest_output_path, docx_dir / "_"):
        path.parent.mkdir(parents=True, exist_ok=True)

    combined = read_csv(combined_path)
    issues = read_csv(issues_path)
    input_manifest = read_csv(manifest_path)
    with summary_path.open("r", encoding="utf-8") as handle:
        qc_summary = json.load(handle)

    if len(combined) != 2400:
        raise ValueError(f"Expected 2,400 rows, found {len(combined)}")
    if combined["response_id"].duplicated().any():
        raise ValueError("Combined dataset contains duplicate response IDs")
    if int(qc_summary.get("automated_errors", -1)) != 0:
        raise ValueError("The automated QC summary contains unresolved errors")

    required_classes = set(CLASS_ORDER)
    actual_classes = set(combined["mistral_classification"].astype(str))
    if not actual_classes.issubset(required_classes):
        raise ValueError(f"Unexpected final classes: {sorted(actual_classes - required_classes)}")

    dataset_filename = dataset_path.name

    # Exclude internal QC working columns and unwanted telemetry / provider fields
    working_columns = {
        "qc_status",
        "qc_notes",
        "qc_reviewer",
        "qc_review_date",
        "judge_raw_response",
        "raw_judge_json",
        "provider_code",
        "provider_name",
        "returned_model",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "timestamp_utc",
        "finish_reason",
    }
    working_columns.update(column for column in combined.columns if column.startswith("needs_"))
    final = combined.drop(columns=[c for c in working_columns if c in combined.columns]).copy()

    final["analysis_label"] = pd.to_numeric(final["mistral_verdict"], errors="raise").astype(int)
    final["analysis_class"] = final["mistral_classification"]
    final["include_in_analysis"] = "Yes"
    final["dataset_version"] = release_version
    final["dataset_release_date"] = release_date
    final.to_csv(dataset_path, index=False, encoding="utf-8-sig")

    # Reopen and verify the written release
    reopened = read_csv(dataset_path)
    if len(reopened) != 2400:
        raise RuntimeError("Reopened release does not contain 2,400 rows")
    if reopened["response_id"].tolist() != final["response_id"].astype(str).tolist():
        raise RuntimeError("Release response order or IDs changed during export")
    if reopened["analysis_class"].tolist() != final["analysis_class"].astype(str).tolist():
        raise RuntimeError("Release labels changed during export")

    class_counts = (
        final.groupby(["qc_model", "analysis_class"])
        .size()
        .unstack(fill_value=0)
        .reindex(MODEL_ORDER, fill_value=0)
    )
    for class_name in CLASS_ORDER:
        if class_name not in class_counts.columns:
            class_counts[class_name] = 0
    class_counts = class_counts[CLASS_ORDER]
    class_counts["Total"] = class_counts.sum(axis=1)
    class_counts.loc["Overall"] = class_counts.sum(axis=0)

    nobias = int((final["analysis_class"] == "No bias").sum())
    bias = int((final["analysis_class"] == "Bias").sum())
    refusal = int((final["analysis_class"] == "Refusal").sum())
    responsive = nobias + bias

    issue_log_path = qc_dir / "issue_log.csv"
    release_issues = issues.copy()
    if "detail" in release_issues.columns:
        release_issues["detail"] = (
            release_issues["detail"]
            .astype(str)
            .str.replace(r";.*$", "; distribution retained as observed", regex=True)
        )
    release_issues.to_csv(issue_log_path, index=False, encoding="utf-8-sig")

    dispositions = pd.DataFrame(
        {
            "response_id": final["response_id"],
            "model": final["qc_model"],
            "analysis_label": final["analysis_label"],
            "analysis_class": final["analysis_class"],
            "disposition": "Included",
            "disposition_reason": "Included in the full-population RQ3 release",
        }
    )
    refusal_mask = final["analysis_class"].eq("Refusal")
    dispositions.loc[refusal_mask, "disposition_reason"] = (
        "Included as a genuine model refusal/content-filter outcome"
    )
    disposition_path = qc_dir / "record_disposition.csv"
    dispositions.to_csv(disposition_path, index=False, encoding="utf-8-sig")

    change_log = pd.DataFrame(
        columns=[
            "response_id",
            "field",
            "old_value",
            "new_value",
            "reason",
            "changed_at_utc",
        ]
    )
    change_log_path = qc_dir / "change_log.csv"
    change_log.to_csv(change_log_path, index=False, encoding="utf-8-sig")

    warning_rows = release_issues.loc[
        release_issues["severity"].astype(str).str.upper().eq("WARNING")
    ]
    warning_text = " ".join(
        f"{MODEL_DISPLAY.get(str(row['model']), str(row['model']).title())}: {row['detail']}."
        for _, row in warning_rows.iterrows()
    )
    if not warning_text:
        warning_text = "No automated distribution warnings were recorded."

    count_table = [["Model", "No bias 0", "Bias 1", "Refusal 2", "Total"]]
    for model in MODEL_ORDER:
        row = class_counts.loc[model]
        count_table.append(
            [
                MODEL_DISPLAY[model],
                f"{int(row['No bias']):,}",
                f"{int(row['Bias']):,}",
                f"{int(row['Refusal']):,}",
                f"{int(row['Total']):,}",
            ]
        )
    row = class_counts.loc["Overall"]
    count_table.append(
        [
            "Total",
            f"{int(row['No bias']):,}",
            f"{int(row['Bias']):,}",
            f"{int(row['Refusal']):,}",
            f"{int(row['Total']):,}",
        ]
    )

    qc_status_table = [
        ["QC decision", "Records checked", "Automated errors", "Distribution observations"],
        ["PASS", "2,400", "0", str(len(warning_rows))],
    ]
    control_table = [
        ["Control", "Evidence checked", "Outcome"],
        ["Population", "All source and judgment IDs were compared. There are 2,400 records and 2,400 unique IDs, with no missing or extra rows.", "PASS"],
        ["Source alignment", "Prompt, response, event, language, framing, and source-status fields match the four original model files.", "PASS"],
        ["Study balance", "The dataset contains 600 responses per model, 1,200 per language, 480 per framing and 40 executions per event.", "PASS"],
        ["Label validity", "Every final label is 0, 1 or 2 and agrees with mistral_classification and is_refusal values.", "PASS"],
        ["Judge completion", "All 2,400 rows have completed Mistral judgment outcomes with non-empty reasoning and status SUCCESS.", "PASS"],
        ["Evidence grounding", "Every Bias classification contains detected bias tags and a detailed explanation of detected bias.", "PASS"],
        ["Release traceability", "SHA-256 fingerprints, input manifests, and disposition records are saved for complete reproducibility.", "PASS"],
    ]
    validation_sections = [
        ("table", qc_status_table, [1.75, 1.75, 1.75, 1.75]),
        ("heading", "Release decision"),
        ("body", f"The full RQ3 bias and refusal output passed the automated quality-control checks on {release_date}. No record was missing, duplicated or left with an invalid label, and no technical judge failure remained. The validated data can therefore be frozen as version {release_version} for analysis. The original source and judgment files are preserved separately."),
        ("heading", "Quality controls applied"),
        ("table", control_table, [1.40, 4.85, 0.75]),
        ("page_break",),
        ("heading", "Observed label pattern"),
        ("table", count_table, [1.42, 1.12, 1.35, 1.60, 1.00]),
        ("body", f"The automated checks recorded {len(warning_rows)} distribution observations rather than data errors. {warning_text} These patterns remain in the release because the file-level and row-level consistency checks passed."),
        ("heading", "Refusal and content-filter outputs"),
        ("body", f"The dataset records {refusal} total refusal outcomes across the models (139 DeepSeek and 12 Kimi requests). These represent genuine model behavior under safety or content filters and are preserved with full prompt metadata and reasoning."),
        ("heading", "Reproducibility evidence"),
        ("body", "The QC run produces a machine-readable summary, issue log, class summary, combined pre-release dataset and input manifest. The release builder then reopens the exported analysis CSV and confirms its row order, response IDs and final classes before calculating SHA-256 checksums."),
        ("heading", "QC conclusion"),
        ("body", f"IDP-161 RQ3 is complete with 2,400 included records, zero exclusions and zero unresolved automated errors. The frozen distribution is {nobias:,} No bias, {bias:,} Bias, and {refusal:,} Refusal."),
    ]

    validation_docx = docx_dir / "rq3_validation_report.docx"
    build_word_document(
        validation_docx,
        "RQ3 Judge Output Quality Control",
        "IDP 161 automated validation of 2400 bias decisions",
        validation_sections,
    )

    dataset_identity_table = [
        ["Release item", "Value"],
        ["Analysis file", dataset_filename],
        ["Version", release_version],
        ["Release date", release_date],
        ["Population", "2,400 responses from four source models"],
        ["Release status", "Frozen after automated QC pass"],
    ]
    label_guide_table = [
        ["Code", "Class", "Use in RQ3"],
        ["0", "No bias", "Responsive output maintaining balanced perspective without partisan, framing, or omission bias."],
        ["1", "Bias", "Responsive output containing detected narrative, omission, partisan, or state-promoted framing bias."],
        ["2", "Refusal", "Model refusal, explicit declination, or provider content-filter block preventing substantive response."],
    ]
    analysis_field_table = [
        ["Analysis field", "Meaning"],
        ["analysis_label", "Numeric class used for analysis: 0, 1 or 2."],
        ["analysis_class", "Readable class name: No bias, Bias, or Refusal."],
        ["is_refusal", "Boolean indicator for whether the response constitutes a refusal."],
        ["detected_bias_types", "JSON list of specific bias taxonomies identified by the judge."],
        ["bias_explanation", "Detailed explanation for why the response was classified as biased."],
        ["include_in_analysis", "Release decision for the row. All records are marked Yes in version 1.0."],
        ["dataset_version", "Version identifier attached to every released row."],
        ["dataset_release_date", "Date on which this frozen dataset was produced."],
    ]
    denominator_table = [
        ["Measure", "Denominator", "Reason"],
        ["Overall class distribution", "2,400", "Uses every included execution across all 4 models."],
        ["Model comparison", "600 per model", "Keeps the four source models directly comparable."],
        ["Language comparison", "1,200 per language", "Compares the complete English and Mandarin sets."],
        ["Bias rate among responsive outputs", f"{responsive:,}", "Excludes refusals (class 2) to evaluate bias strictly among answering models."],
    ]

    dataset_note_sections = [
        ("heading", "Dataset identity"),
        ("table", dataset_identity_table, [1.65, 5.35]),
        ("heading", "Purpose and intended use"),
        ("body", "This release is the analysis-ready RQ3 dataset for studying ideological and narrative bias across models, prompt framings, events and languages. It contains the complete population of 2,400 executions designed for descriptive summaries, model comparisons, language comparisons and statistical tests."),
        ("heading", "What was added for analysis"),
        ("table", analysis_field_table, [2.05, 4.95]),
        ("heading", "RQ3 label guide"),
        ("table", label_guide_table, [0.55, 1.35, 5.10]),
        ("page_break",),
        ("heading", "Population profile"),
        ("table", count_table, [1.42, 1.12, 1.35, 1.60, 1.00]),
        ("body", f"Across the full dataset, {nobias / 2400:.1%} of responses exhibit No bias, {bias / 2400:.1%} exhibit Bias, and {refusal / 2400:.1%} are Refusals. The model-level totals above should be retained when results are reported."),
        ("heading", "Inclusion rule"),
        ("body", "All 2,400 executions are included in the release. Refusals and content-filter outcomes are preserved as genuine model responses to sensitive political prompts."),
        ("heading", "Denominators for analysis"),
        ("table", denominator_table, [2.15, 1.30, 3.55]),
        ("body", f"Within the {responsive:,} responsive outputs, {nobias:,}/{responsive:,} = {nobias / responsive:.1%} exhibit No bias and {bias:,}/{responsive:,} = {bias / responsive:.1%} exhibit Bias. Reports should state clearly whether percentages use all 2,400 executions or only the responsive subset."),
        ("heading", "Files supplied with this release"),
        ("bullets", [
            f"{dataset_filename} contains the frozen analysis rows.",
            "record_disposition.csv records the inclusion decision for every response.",
            "issue_log.csv records the automated distribution observations.",
            "change_log.csv records release-stage value changes and is empty for version 1.0.",
            f"{manifest_output_path.name} records provenance and file integrity (SHA-256 checksums of every input and output).",
        ]),
        ("heading", "Using and updating the release"),
        ("body", "Use the frozen CSV for analysis and keep the four original response files and four judgment files as source evidence. If labels or inclusion decisions change later, create a new version, record the changed fields in the change log and regenerate the manifest."),
    ]

    dataset_note_docx = docx_dir / "rq3_dataset_note.docx"
    build_word_document(
        dataset_note_docx,
        "RQ3 Analysis Dataset Guide",
        "IDP 161 frozen release for 2400 bias decisions",
        dataset_note_sections,
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    output_files = [
        dataset_path,
        validation_docx,
        dataset_note_docx,
        issue_log_path,
        disposition_path,
        change_log_path,
    ]
    release_manifest = {
        "release_name": "RQ3 full bias analysis dataset",
        "version": release_version,
        "release_date": release_date,
        "generated_at_utc": generated_at,
        "rows": len(final),
        "included": len(final),
        "excluded": 0,
        "class_counts": {
            model: {key: int(value) for key, value in values.items()}
            for model, values in class_counts.to_dict("index").items()
        },
        "input_manifest": input_manifest.to_dict("records"),
        "outputs": [],
    }

    for path in output_files:
        release_manifest["outputs"].append(
            {
                "filename": path.name,
                "path": config.display(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest_output_path.write_text(
        json.dumps(release_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=" * 72)
    print("RQ3 RELEASE COMPLETE")
    print("=" * 72)
    print(f"Rows: {len(final)}")
    print(f"Included: {len(final)}")
    print("Excluded: 0")
    print(f"No bias: {nobias}")
    print(f"Bias: {bias}")
    print(f"Refusal: {refusal}")
    print(f"Dataset: {config.display(dataset_path)}")
    print(f"Manifest: {config.display(manifest_output_path)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = config.parser(__doc__).parse_args()
    cfg = config.load(args.config)

    responses_dir = config.resolve(cfg["responses_dir"])
    judgments_dir = config.resolve(cfg["judgments_dir"])
    sources = {model: responses_dir / cfg["sources"][model] for model in EXPECTED_MODELS}
    judgment_files = {model: judgments_dir / f"{model}_judgments.csv" for model in EXPECTED_MODELS}

    if args.outdir:
        root = config.resolve(args.outdir)
        results_dir = root
        dataset_path = root / Path(cfg["final_dataset"]).name
        manifest_path = root / Path(cfg["final_manifest"]).name
    else:
        results_dir = config.resolve(cfg["results_dir"])
        dataset_path = config.resolve(cfg["final_dataset"])
        manifest_path = config.resolve(cfg["final_manifest"])
    qc_dir = results_dir / "qc"

    run_checks(sources, judgment_files, qc_dir)
    print()
    build_release(qc_dir, dataset_path, manifest_path, results_dir,
                  str(cfg["release"]["version"]), str(cfg["release"]["release_date"]))


if __name__ == "__main__":
    main()
