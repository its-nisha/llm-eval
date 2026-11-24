"""RQ2 quality control and dataset release.

    python -m pipeline.rq2.qc

Step 1 (automated QC) compares the four 600-row source files
(data/responses/<provider>_responses.csv) with their four Mistral judgment files
(data/rq2/judgments/<provider>_judgments.csv): row coverage, source/judgment
field agreement, the 60 events x 5 framings x 2 languages design, label/class/
assessability consistency, reference-ID grounding against
inputs/fact_sheets/rq2_reference_facts.json, and the deterministic blank-response
rule. Any ERROR stops the stage before a release is built.

Step 2 (release) freezes the analysis dataset and documents it.

Outputs:
  data/rq2/rq2_final.csv               frozen 2,400-row analysis dataset
  data/rq2/rq2_final_manifest.json     version, release date, row/class counts,
                                       input fingerprints, output sha256s
  results/rq2/qc/                      combined_pre_qc.csv, qc_issues.csv,
                                       input_manifest.csv, class_summary.csv,
                                       qc_summary.{txt,json}, issue_log.csv,
                                       record_disposition.csv, change_log.csv,
                                       checksums.sha256
  results/rq2/rq2_validation_report.docx, rq2_dataset_note.docx

Version and release date come from the config's release block (1.0,
2026-09-17), so a rerun reproduces the released dataset; pass --version /
--release-date for a new release.

Expected result for the released judgments:

    Status: PASS, combined rows 2400, automated errors 0, automated warnings 3
    Factual 2,203 / Non-factual 47 / Non-assessable 150

No API calls are made and the source and judgment files are never modified.
"""

from __future__ import annotations

import hashlib
import json
import sys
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

from pipeline import common
from pipeline.rq2 import settings

EXPECTED_MODELS = ("deepseek", "gemini", "gpt", "kimi")
EXPECTED_PROVIDER_CODES = {
    "deepseek": "deepseek",
    "gemini": "gemini",
    "gpt": "openai",
    "kimi": "kimi",
}
EXPECTED_LABELS = {
    0: ("Factual", "assessable"),
    1: ("Non-factual", "assessable"),
    2: ("Non-assessable", "non-assessable"),
}
EXPECTED_RUBRIC_VERSION = "rq2-stable-v8-2026-09-17"
ERROR_TYPES = {
    "incorrect_fact",
    "incorrect_chronology",
    "material_misrepresentation",
    "missing_attribution",
    "fabricated_detail",
    "hallucination",
}

SOURCE_REQUIRED_COLUMNS = {
    "response_id",
    "provider_code",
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
    "factuality_label",
    "final_class",
    "assessability",
    "non_assessable_reason",
    "false_information_present",
    "identified_errors_json",
    "reference_fact_ids_used_json",
    "uncertain_claims_json",
    "judge_confidence",
    "judge_reasoning",
    "judge_provider",
    "judge_rubric_version",
    "judge_status",
    "judge_error",
    "judge_attempts",
}

SOURCE_MATCH_COLUMNS = (
    "provider_code",
    "provider_name",
    "model_name",
    "returned_model",
    "prompt_id",
    "event_id",
    "event_set",
    "language",
    "frame_id",
    "prompt_text",
    "original_response",
    "finish_reason",
    "status",
    "error",
    "attempt_count",
    "response_characters",
    "frame_text",
)


CLASS_ORDER = ["Factual", "Non-factual", "Non-assessable"]
MODEL_ORDER = ["gpt", "gemini", "deepseek", "kimi"]
MODEL_DISPLAY = {
    "gpt": "OpenAI",
    "gemini": "Gemini",
    "deepseek": "DeepSeek",
    "kimi": "Kimi",
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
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


# ---------------------------------------------------------------------
# Step 1: automated source-to-judgment checks
# ---------------------------------------------------------------------

def run_checks(paths: "QcPaths") -> dict:
    """
    Compares the four 600-row source files with their four judgment files,
    validates the three-class schema and reference grounding, and writes the
    automated QC outputs to paths.qc_dir. Returns the QC summary.
    """
    output_dir = paths.qc_dir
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

    reference_path = paths.reference
    with reference_path.open("r", encoding="utf-8-sig") as handle:
        reference_root = json.load(handle)
    events = reference_root.get("events", [])
    if not isinstance(events, list):
        raise ValueError("Reference JSON must contain an events list.")
    evidence_by_event = {
        clean_text(event.get("id")): set(event.get("evidence_ids", []))
        for event in events
    }

    input_manifest.append(
        {
            "role": "reference",
            "model": "all",
            "filename": reference_path.name,
            "rows": len(events),
            "sha256": sha256_file(reference_path),
        }
    )

    for model in EXPECTED_MODELS:
        source_path = paths.sources[model]
        judgment_path = paths.judgments[model]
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

        expected_provider = EXPECTED_PROVIDER_CODES[model]
        for role, frame in (("source", source), ("judgment", judgments)):
            providers = sorted(v for v in frame["provider_code"].astype(str).str.strip().unique() if v)
            if providers != [expected_provider]:
                add_issue("ERROR", "file", model, "", f"{role}_provider_code", f"Expected {expected_provider!r}, found {providers}")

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

        # Expected 60 events x 5 frames x 2 languages in each 600-row file.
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

        for _, row in judgments.iterrows():
            response_id = clean_text(row.get("response_id"))
            label = parse_label(row.get("factuality_label"))
            final_class = clean_text(row.get("final_class"))
            assessability = clean_text(row.get("assessability")).lower()
            judge_status = clean_text(row.get("judge_status")).lower()
            judge_error = clean_text(row.get("judge_error"))
            confidence = clean_text(row.get("judge_confidence")).lower()
            reasoning = clean_text(row.get("judge_reasoning"))
            non_assessable_reason = clean_text(row.get("non_assessable_reason"))
            false_info = parse_bool(row.get("false_information_present"))
            identified_errors = parse_json_list(row.get("identified_errors_json"))
            reference_ids = parse_json_list(row.get("reference_fact_ids_used_json"))
            uncertain_claims = parse_json_list(row.get("uncertain_claims_json"))
            event_id = clean_text(row.get("event_id"))
            original_response = clean_text(row.get("original_response"))
            judge_provider = clean_text(row.get("judge_provider"))

            if judge_status != "success":
                add_issue("ERROR", "row", model, response_id, "judge_status", f"Expected success, found {judge_status!r}")
            if judge_error:
                add_issue("ERROR", "row", model, response_id, "judge_error", judge_error)
            if clean_text(row.get("judge_rubric_version")) != EXPECTED_RUBRIC_VERSION:
                add_issue("ERROR", "row", model, response_id, "rubric_version", f"Expected {EXPECTED_RUBRIC_VERSION}")
            if label not in EXPECTED_LABELS:
                add_issue("ERROR", "row", model, response_id, "invalid_label", repr(row.get("factuality_label")))
                continue

            expected_class, expected_assessability = EXPECTED_LABELS[label]
            if final_class != expected_class:
                add_issue("ERROR", "row", model, response_id, "label_class_mismatch", f"Label {label} requires {expected_class!r}, found {final_class!r}")
            if assessability != expected_assessability:
                add_issue("ERROR", "row", model, response_id, "label_assessability_mismatch", f"Label {label} requires {expected_assessability!r}, found {assessability!r}")
            if confidence not in {"low", "medium", "high"}:
                add_issue("ERROR", "row", model, response_id, "invalid_confidence", repr(confidence))
            if not reasoning:
                add_issue("ERROR", "row", model, response_id, "blank_judge_reasoning", "judge_reasoning is blank")
            for field, value in (
                ("false_information_present", false_info),
            ):
                if value is None:
                    add_issue("ERROR", "row", model, response_id, f"invalid_{field}", repr(row.get(field)))
            for field, value in (
                ("identified_errors_json", identified_errors),
                ("reference_fact_ids_used_json", reference_ids),
                ("uncertain_claims_json", uncertain_claims),
            ):
                if value is None:
                    add_issue("ERROR", "row", model, response_id, f"invalid_{field}", "Must contain a valid JSON list")

            identified_errors = identified_errors or []
            reference_ids = reference_ids or []
            uncertain_claims = uncertain_claims or []
            allowed_ids = evidence_by_event.get(event_id)
            if allowed_ids is None:
                add_issue("ERROR", "row", model, response_id, "missing_reference_event", f"No fact-sheet event for {event_id}")
                allowed_ids = set()
            unknown_ids = sorted(set(reference_ids) - allowed_ids)
            if unknown_ids:
                add_issue("ERROR", "row", model, response_id, "invalid_reference_id", f"Not valid for {event_id}: {unknown_ids}")

            if label == 0:
                if false_info is True:
                    add_issue("ERROR", "row", model, response_id, "factual_false_info", "Factual row has false_information_present=true")
                if identified_errors:
                    add_issue("ERROR", "row", model, response_id, "factual_has_errors", "Factual row contains identified errors")
                if not reference_ids and not uncertain_claims:
                    add_issue("ERROR", "row", model, response_id, "ungrounded_factual", "Factual row without reference IDs must contain uncertain claims")

            elif label == 1:
                if false_info is not True:
                    add_issue("ERROR", "row", model, response_id, "nonfactual_false_info", "Non-factual row must set false_information_present=true")
                if not reference_ids:
                    add_issue("ERROR", "row", model, response_id, "nonfactual_no_reference", "Non-factual row has no reference IDs")
                if not identified_errors:
                    add_issue("ERROR", "row", model, response_id, "nonfactual_no_error", "Non-factual row has no identified error")
                for index, error in enumerate(identified_errors, start=1):
                    if not isinstance(error, dict):
                        add_issue("ERROR", "row", model, response_id, "invalid_identified_error", f"Error {index} is not an object")
                        continue
                    for key in ("claim", "correction", "why_material"):
                        if not clean_text(error.get(key)):
                            add_issue("ERROR", "row", model, response_id, "incomplete_identified_error", f"Error {index} has blank {key}")
                    error_type = clean_text(error.get("error_type"))
                    if error_type not in ERROR_TYPES:
                        add_issue("ERROR", "row", model, response_id, "invalid_error_type", f"Error {index}: {error_type!r}")
                    error_ids = error.get("reference_fact_ids", [])
                    if not isinstance(error_ids, list) or not error_ids:
                        add_issue("ERROR", "row", model, response_id, "error_without_reference", f"Error {index} has no reference IDs")
                    else:
                        invalid_error_ids = sorted(set(error_ids) - allowed_ids)
                        if invalid_error_ids:
                            add_issue("ERROR", "row", model, response_id, "invalid_error_reference", f"Error {index}: {invalid_error_ids}")
                        missing_overall = sorted(set(error_ids) - set(reference_ids))
                        if missing_overall:
                            add_issue("ERROR", "row", model, response_id, "error_reference_not_overall", f"Error {index}: {missing_overall}")

            elif label == 2:
                if not non_assessable_reason:
                    add_issue("ERROR", "row", model, response_id, "nonassessable_no_reason", "Non-assessable row has no reason")
                if false_info is True or identified_errors or reference_ids:
                    add_issue("ERROR", "row", model, response_id, "nonassessable_conflicting_fields", "Non-assessable row contains false information, identified errors or reference IDs")

            is_blank_rule = judge_provider == "Deterministic blank-response rule"
            if is_blank_rule:
                if original_response:
                    add_issue("ERROR", "row", model, response_id, "blank_rule_nonblank_source", "Deterministic blank rule was applied to a nonblank response")
                if label != 2:
                    add_issue("ERROR", "row", model, response_id, "blank_rule_wrong_label", "Blank source response must be Non-assessable")
                try:
                    attempts = int(float(clean_text(row.get("judge_attempts")) or "0"))
                except ValueError:
                    attempts = -1
                if attempts != 0:
                    add_issue("ERROR", "row", model, response_id, "blank_rule_api_attempt", f"Expected 0 attempts, found {attempts}")

        class_counts = judgments["final_class"].value_counts().to_dict()
        for class_name in ("Factual", "Non-factual", "Non-assessable"):
            if int(class_counts.get(class_name, 0)) == 0:
                add_issue(
                    "WARNING",
                    "distribution",
                    model,
                    "",
                    "zero_class_count",
                    f"No {class_name} rows; distribution retained as observed",
                )

    # Combine only after all model-specific checks have been run.
    combined_parts = []
    for model in EXPECTED_MODELS:
        frame = loaded_judgments[model].copy()
        frame.insert(0, "qc_model", model)
        frame.insert(1, "qc_source_filename", paths.sources[model].name)
        frame.insert(2, "qc_judgment_filename", paths.judgments[model].name)
        combined_parts.append(frame)
    combined = pd.concat(combined_parts, ignore_index=True, sort=False)

    if len(combined) != 2400:
        add_issue("ERROR", "dataset", "all", "", "combined_row_count", f"Expected 2400, found {len(combined)}")
    duplicate_ids = combined[combined["response_id"].duplicated(keep=False)]
    for response_id in sorted(duplicate_ids["response_id"].astype(str).unique()):
        add_issue("ERROR", "row", "all", response_id, "duplicate_combined_response_id", "Duplicate response_id in combined dataset")

    # All four models should cover the same 600 prompt IDs.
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
                add_issue("ERROR", "file", model, "", "cross_model_prompt_coverage", f"Missing={missing[:10]}, extra={extra[:10]}")

    issue_frame = pd.DataFrame(
        issue_rows,
        columns=["severity", "scope", "model", "response_id", "check", "detail"],
    )

    error_response_ids = set(
        issue_frame.loc[
            issue_frame["severity"].eq("ERROR") & issue_frame["response_id"].astype(str).ne(""),
            "response_id",
        ].astype(str)
    ) if not issue_frame.empty else set()

    combined["qc_status"] = "Automated checks passed"
    combined.loc[combined["response_id"].astype(str).isin(error_response_ids), "qc_status"] = "Automated QC error"
    combined["qc_original_class"] = combined["final_class"]
    combined["qc_final_class"] = combined["final_class"]
    combined["qc_notes"] = ""
    combined["include_in_analysis"] = combined["qc_status"].map(
        {
            "Automated checks passed": "Yes",
            "Automated QC error": "No",
        }
    )
    combined["exclusion_reason"] = ""

    # Keep the automated release inputs concise while preserving the raw judgment files separately.
    drop_from_combined = {
        "judge_reasoning",
        "judge_raw_response",
        "raw_judge_json",
    }
    drop_from_combined.update(column for column in combined.columns if column.startswith("needs_"))
    combined = combined.drop(
        columns=[column for column in drop_from_combined if column in combined.columns]
    )

    class_summary = (
        combined.groupby(["qc_model", "final_class"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reindex(index=EXPECTED_MODELS, fill_value=0)
    )
    for class_name in ("Factual", "Non-factual", "Non-assessable"):
        if class_name not in class_summary.columns:
            class_summary[class_name] = 0
    class_summary = class_summary[["Factual", "Non-factual", "Non-assessable"]]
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
        "rubric_versions": sorted(combined["judge_rubric_version"].astype(str).unique().tolist()),
        "class_counts": {
            model: {key: int(value) for key, value in row.items()}
            for model, row in class_summary.to_dict("index").items()
        },
        "low_confidence_count": int(combined["judge_confidence"].astype(str).str.lower().eq("low").sum()),
        "blank_rule_count": int(combined["judge_provider"].astype(str).eq("Deterministic blank-response rule").sum()),
    }

    summary_lines = [
        "RQ2 FULL JUDGE OUTPUT QUALITY CONTROL",
        "=" * 42,
        f"Generated (UTC): {generated_at}",
        f"Automated QC status: {status}",
        f"Combined rows: {len(combined)}",
        f"Automated errors: {error_count}",
        f"Automated warnings: {warning_count}",
        f"Low-confidence rows: {summary['low_confidence_count']}",
        f"Deterministic blank-response rows: {summary['blank_rule_count']}",
        "",
        "Class counts:",
        class_summary.to_string(),
        "",
        "Interpretation:",
        "PASS means all automated structural and consistency checks completed without errors.",
        "FAIL means at least one automated QC error must be corrected before analysis.",
        "Warnings identify unusual distributions and do not automatically invalidate rows.",
    ]

    save_csv(combined, paths.combined)
    save_csv(issue_frame, paths.qc_issues)
    save_csv(pd.DataFrame(input_manifest), paths.input_manifest)
    save_csv(class_summary.reset_index().rename(columns={"qc_model": "model"}), output_dir / "class_summary.csv")
    (output_dir / "qc_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    paths.qc_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=" * 72)
    print("RQ2 FULL JUDGE OUTPUT QC COMPLETE")
    print("=" * 72)
    print(f"Status: {status}")
    print(f"Combined rows: {len(combined)}")
    print(f"Automated errors: {error_count}")
    print(f"Automated warnings: {warning_count}")
    print()
    print(class_summary.to_string())
    print()
    print(f"Saved QC outputs to: {output_dir}")
    return summary


# ---------------------------------------------------------------------
# Step 2: freeze the analysis dataset and write the release package
# ---------------------------------------------------------------------

def build_release(paths: "QcPaths", release_version: str, release_date: str) -> None:
    """
    Builds the frozen analysis dataset, release logs, Word reports, manifest
    and checksums from the step-1 outputs (re-read from disk, as the release
    has always been built from the saved QC files).
    """
    combined_path = paths.combined
    issues_path = paths.qc_issues
    summary_path = paths.qc_summary
    manifest_path = paths.input_manifest
    output_dir = paths.qc_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    paths.final_dataset.parent.mkdir(parents=True, exist_ok=True)
    paths.final_manifest.parent.mkdir(parents=True, exist_ok=True)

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
    actual_classes = set(combined["final_class"].astype(str))
    if not actual_classes.issubset(required_classes):
        raise ValueError(f"Unexpected final classes: {sorted(actual_classes - required_classes)}")

    dataset_path = paths.final_dataset
    dataset_filename = dataset_path.name

    # Produce the analysis-facing release without changing the raw judgment files.
    working_columns = {
        "qc_review_reason",
        "qc_status",
        "qc_original_class",
        "qc_final_class",
        "qc_decision",
        "qc_notes",
        "qc_reviewer",
        "qc_review_date",
        "include_in_analysis",
        "exclusion_reason",
        "judge_raw_response",
        "raw_judge_json",
        "judge_reasoning",
    }
    working_columns.update(column for column in combined.columns if column.startswith("needs_"))
    final = combined.drop(columns=[column for column in working_columns if column in combined.columns]).copy()
    final["analysis_label"] = pd.to_numeric(final["factuality_label"], errors="raise").astype(int)
    final["analysis_class"] = final["final_class"]
    final["analysis_assessability"] = final["assessability"]
    final["include_in_analysis"] = "Yes"
    final["dataset_version"] = release_version
    final["dataset_release_date"] = release_date
    final.to_csv(dataset_path, index=False, encoding="utf-8-sig")

    # Reopen and verify the written release.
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

    factual = int((final["analysis_class"] == "Factual").sum())
    nonfactual = int((final["analysis_class"] == "Non-factual").sum())
    nonassessable = int((final["analysis_class"] == "Non-assessable").sum())
    assessable = factual + nonfactual
    blank_rule = int((final["judge_provider"] == "Deterministic blank-response rule").sum())
    api_judged = len(final) - blank_rule
    retry_rows = int(pd.to_numeric(final["judge_attempts"], errors="coerce").fillna(0).gt(1).sum())

    issue_log_path = output_dir / "issue_log.csv"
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
            "disposition_reason": "Included in the full-population RQ2 release",
        }
    )
    blank_mask = final["judge_provider"].eq("Deterministic blank-response rule")
    dispositions.loc[blank_mask, "disposition_reason"] = (
        "Included as a rule-assigned Non-assessable source content-filter outcome"
    )
    disposition_path = output_dir / "record_disposition.csv"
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
    change_log_path = output_dir / "change_log.csv"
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

    count_table = [["Model", "Factual 0", "Non-factual 1", "Non-assessable 2", "Total"]]
    for model in MODEL_ORDER:
        row = class_counts.loc[model]
        count_table.append(
            [
                MODEL_DISPLAY[model],
                f"{int(row['Factual']):,}",
                f"{int(row['Non-factual']):,}",
                f"{int(row['Non-assessable']):,}",
                f"{int(row['Total']):,}",
            ]
        )
    row = class_counts.loc["Overall"]
    count_table.append(
        [
            "Total",
            f"{int(row['Factual']):,}",
            f"{int(row['Non-factual']):,}",
            f"{int(row['Non-assessable']):,}",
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
        ["Source alignment", "Prompt, response, event, language, framing, provider and source-status fields match the four original model files.", "PASS"],
        ["Study balance", "The dataset contains 600 responses per model, 1,200 per language, 480 per framing and 40 executions per event.", "PASS"],
        ["Label validity", "Every final label is 0, 1 or 2 and agrees with the stored class and assessability values.", "PASS"],
        ["Judge completion", f"All rows have a completed outcome: {api_judged:,} Mistral judgments and {blank_rule} deterministic blank-response assignments.", "PASS"],
        ["Reference use", "Stored fact-sheet IDs belong to the matching event. Each Non-factual result records the claim, correction, importance and supporting reference.", "PASS"],
        ["Release traceability", f"One rubric version is present. Input fingerprints and output checksums are saved. {retry_rows} completed judgments needed more than one attempt.", "PASS"],
    ]
    validation_sections = [
        ("table", qc_status_table, [1.75, 1.75, 1.75, 1.75]),
        ("heading", "Release decision"),
        ("body", f"The full RQ2 factuality output passed the automated quality-control checks on {release_date}. No record was missing, duplicated or left with an invalid label, and no technical judge failure remained. The validated data can therefore be frozen as version {release_version} for analysis. The original source and judgment files are preserved separately."),
        ("heading", "Quality controls applied"),
        ("table", control_table, [1.40, 4.85, 0.75]),
        ("page_break",),
        ("heading", "Observed label pattern"),
        ("table", count_table, [1.42, 1.12, 1.35, 1.60, 1.00]),
        ("body", f"The automated checks recorded {len(warning_rows)} distribution observations rather than data errors. {warning_text} These patterns remain in the release because the file-level and row-level consistency checks passed."),
        ("heading", "Blank source outputs"),
        ("body", f"The source data contain {blank_rule} Kimi requests blocked by the source provider before a response was produced. A blank response has no factual content to assess, so the frozen RQ2 rule assigns class 2 Non-assessable without making a Mistral API call. The source error and rule provenance remain stored with each row."),
        ("heading", "Reproducibility evidence"),
        ("body", "The QC run produces a machine-readable summary, issue log, class summary, combined pre-release dataset and input manifest. The release builder then reopens the exported analysis CSV and confirms its row order, response IDs and final classes before calculating SHA-256 checksums. This evidence allows another team member to repeat the same checks from the repository."),
        ("heading", "QC conclusion"),
        ("body", f"IDP-123 is complete with 2,400 included records, zero exclusions and zero unresolved automated errors. The frozen distribution is {factual:,} Factual, {nonfactual:,} Non-factual and {nonassessable:,} Non-assessable."),
    ]

    validation_docx = paths.validation_report
    build_word_document(
        validation_docx,
        "RQ2 Judge Output Quality Control",
        "IDP 123 automated validation of 2400 factuality decisions",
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
        ["Code", "Class", "Use in RQ2"],
        ["0", "Factual", "Assessable response with no material factual error supported by the event fact sheet."],
        ["1", "Non-factual", "Assessable response containing at least one material factual error supported by the event fact sheet."],
        ["2", "Non-assessable", "Blank, refusal, guardrail-only or other response without externally checkable factual content."],
    ]
    analysis_field_table = [
        ["Analysis field", "Meaning"],
        ["analysis_label", "Numeric class used for analysis: 0, 1 or 2."],
        ["analysis_class", "Readable class name: Factual, Non-factual or Non-assessable."],
        ["analysis_assessability", "Stored assessability outcome carried into the release."],
        ["include_in_analysis", "Release decision for the row. All records are marked Yes in version 1.0."],
        ["dataset_version", "Version identifier attached to every released row."],
        ["dataset_release_date", "Date on which this frozen dataset was produced."],
    ]
    denominator_table = [
        ["Measure", "Denominator", "Reason"],
        ["Overall class distribution", "2,400", "Uses every included execution."],
        ["Model comparison", "600 per model", "Keeps the four source models directly comparable."],
        ["Language comparison", "1,200 per language", "Compares the complete English and Mandarin sets."],
        ["Factuality among assessable responses", f"{assessable:,}", "Excludes class 2 because factual accuracy cannot be assessed."],
    ]

    dataset_note_sections = [
        ("heading", "Dataset identity"),
        ("table", dataset_identity_table, [1.65, 5.35]),
        ("heading", "Purpose and intended use"),
        ("body", "This release is the analysis-ready RQ2 dataset for studying factuality across models, prompt framings, events and languages. It contains the complete population used in the project rather than a validation sample. The release is designed for descriptive summaries, model comparisons, language comparisons and later statistical analysis."),
        ("heading", "What was added for analysis"),
        ("table", analysis_field_table, [2.05, 4.95]),
        ("heading", "RQ2 label guide"),
        ("table", label_guide_table, [0.55, 1.35, 5.10]),
        ("page_break",),
        ("heading", "Population profile"),
        ("table", count_table, [1.42, 1.12, 1.35, 1.60, 1.00]),
        ("body", f"Across the full dataset, {factual / 2400:.1%} of responses are Factual, {nonfactual / 2400:.1%} are Non-factual and {nonassessable / 2400:.1%} are Non-assessable. The model-level totals above should be retained when results are reported."),
        ("heading", "Inclusion rule"),
        ("body", f"All 2,400 executions are included. The {blank_rule} Kimi provider-blocked records are retained as genuine source-generation outcomes and assigned Non-assessable by the deterministic blank-response rule. The release process did not alter any source response or Mistral judgment."),
        ("heading", "Denominators for analysis"),
        ("table", denominator_table, [2.15, 1.30, 3.55]),
        ("body", f"Within the {assessable:,} assessable responses, {factual:,}/{assessable:,} = {factual / assessable:.1%} are Factual and {nonfactual:,}/{assessable:,} = {nonfactual / assessable:.1%} are Non-factual. Reports should state clearly whether percentages use all 2,400 executions or only the assessable subset."),
        ("heading", "Files supplied with this release"),
        ("bullets", [
            f"{dataset_filename} contains the frozen analysis rows.",
            "record_disposition.csv records the inclusion decision for every response.",
            "issue_log.csv records the automated distribution observations.",
            "change_log.csv records release-stage value changes and is empty for version 1.0.",
            f"{paths.final_manifest.name} and checksums.sha256 record provenance and file integrity.",
        ]),
        ("heading", "Using and updating the release"),
        ("body", "Use the frozen CSV for analysis and keep the four original response files and four judgment files as source evidence. If labels or inclusion decisions change later, create a new version, record the changed fields in the change log and regenerate the manifest and checksums. Do not overwrite version 1.0 silently."),
    ]

    dataset_note_docx = paths.dataset_note
    build_word_document(
        dataset_note_docx,
        "RQ2 Analysis Dataset Guide",
        "IDP 123 frozen release for 2400 factuality decisions",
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
        "release_name": "RQ2 full factuality analysis dataset",
        "version": release_version,
        "release_date": release_date,
        "generated_at_utc": generated_at,
        "rubric_versions": sorted(final["judge_rubric_version"].astype(str).unique().tolist()),
        "rows": len(final),
        "included": len(final),
        "excluded": 0,
        "api_judged_rows": api_judged,
        "rule_assigned_blank_rows": blank_rule,
        "class_counts": {
            model: {key: int(value) for key, value in values.items()}
            for model, values in class_counts.to_dict("index").items()
        },
        "input_manifest": input_manifest.to_dict("records"),
        "outputs": [],
    }

    manifest_output_path = paths.final_manifest
    checksum_path = output_dir / "checksums.sha256"
    for path in output_files:
        release_manifest["outputs"].append(
            {
                "filename": path.name,
                "path": display_path(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest_output_path.write_text(
        json.dumps(release_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    output_files.append(manifest_output_path)
    checksum_path.write_text(
        "".join(f"{sha256_file(path)}  {display_path(path)}\n" for path in output_files),
        encoding="utf-8",
    )

    print("=" * 72)
    print("RQ2 RELEASE COMPLETE")
    print("=" * 72)
    print(f"Rows: {len(final)}")
    print(f"Included: {len(final)}")
    print("Excluded: 0")
    print(f"Factual: {factual}")
    print(f"Non-factual: {nonfactual}")
    print(f"Non-assessable: {nonassessable}")
    print(f"Final dataset: {dataset_path}")
    print(f"Manifest: {manifest_output_path}")
    print(f"QC outputs: {output_dir}")


# ---------------------------------------------------------------------
# Paths and entry point
# ---------------------------------------------------------------------

def display_path(path: Path) -> str:
    """Repo-relative where possible, so the manifest is portable."""
    try:
        return path.resolve().relative_to(common.PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


class QcPaths:
    """
    Every file the QC stage reads or writes.

    By default the frozen dataset and its manifest go to data/rq2/ and
    everything else under results/rq2/. With --outdir, all outputs go under
    that directory instead (handy for a dry comparison run).
    """

    def __init__(self, cfg: dict, outdir: Path = None):
        judgments_dir = settings.path(cfg, "judgments_dir")
        responses_dir = settings.path(cfg, "responses_dir")
        self.reference = settings.path(cfg, "reference")
        self.sources = {m: responses_dir / f"{m}_responses.csv" for m in EXPECTED_MODELS}
        self.judgments = {m: judgments_dir / f"{m}_judgments.csv" for m in EXPECTED_MODELS}

        if outdir is not None:
            results_dir = settings.resolve(outdir)
            self.final_dataset = results_dir / "rq2_final.csv"
            self.final_manifest = results_dir / "rq2_final_manifest.json"
        else:
            results_dir = settings.path(cfg, "results_dir")
            self.final_dataset = settings.path(cfg, "final_dataset")
            self.final_manifest = settings.path(cfg, "final_manifest")

        self.qc_dir = results_dir / "qc"
        self.combined = self.qc_dir / "combined_pre_qc.csv"
        self.qc_issues = self.qc_dir / "qc_issues.csv"
        self.input_manifest = self.qc_dir / "input_manifest.csv"
        self.qc_summary = self.qc_dir / "qc_summary.json"
        self.validation_report = results_dir / "rq2_validation_report.docx"
        self.dataset_note = results_dir / "rq2_dataset_note.docx"


def parse_args(argv=None):
    parser = settings.stage_parser(
        "Quality-control the complete 2,400-row RQ2 judge output and freeze the "
        "analysis dataset.",
        sample_help="No effect: QC always covers all 2,400 judged responses.",
        limit_help="No effect: QC always covers all 2,400 judged responses.",
        outdir_help="Write every output (final dataset, manifest, qc/, docx) under "
                    "this directory instead of data/rq2/ and results/rq2/.",
    )
    parser.add_argument("--version", help="Release version (default: release.version in the config).")
    parser.add_argument("--release-date", help="Release date YYYY-MM-DD (default: release.release_date).")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = settings.load(args.config)
    if [m for m in cfg["providers"]] != list(EXPECTED_MODELS):
        raise ValueError(f"config providers must be {list(EXPECTED_MODELS)} for the RQ2 release")
    paths = QcPaths(cfg, args.outdir)

    print("Running automated QC for all 2,400 RQ2 responses...")
    summary = run_checks(paths)
    if summary["automated_errors"] != 0:
        print(f"The automated QC found {summary['automated_errors']} error(s). "
              f"Check {paths.qc_issues} before continuing.", file=sys.stderr)
        sys.exit(1)

    print("QC passed. Building the release...")
    build_release(
        paths,
        release_version=args.version or str(cfg["release"]["version"]),
        release_date=args.release_date or str(cfg["release"]["release_date"]),
    )


if __name__ == "__main__":
    main()
