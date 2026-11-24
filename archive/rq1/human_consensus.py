"""
Rewrites RQ1's human annotation workbook in the RQ2/RQ3 consensus layout.

docs/rq1/iaa_combined_annotation_sheet.xlsx is the annotators' own record: a
side-by-side 'All 300 Comparison' sheet (Team_Tier vs Usman_Tier) and an 'IAA
Summary' sheet. RQ2 and RQ3 keep their human labels as
data/rqN/human_annotations/human_consensus_300.xlsx with a 'Summary' sheet and
a 'Final Consensus' sheet (First_* / Second_* / Consensus_* columns), which
pipeline/agreement.py reads directly. This writes RQ1's labels in that layout:

    data/rq1/human_annotations/human_consensus_300.xlsx

Mapping:
    First_*       Team_Tier / Team_Confidence / Team_Notes, by Team_Annotated_By
    Second_*      Usman_Tier / Usman_Confidence / Usman_Notes
    Consensus_*   Team_Tier: no separate consensus was recorded, and Team_Tier
                  is what the judge has always been scored against
    Resolution_Source
                  'Original agreement', or for a row the workbook records as a
                  disagreement (Difference column) or whose labels still differ,
                  'Team label (...)' with the two original classes

Labels are rewritten from the workbook's numbering (1 = Hard Refusal,
2 = Soft Evasion) to the pipeline's judge.TIER_LABELS (1 = Soft evasion,
2 = Hard refusal), so the file needs no remapping on the way in.

The Summary sheet's human-human figures come from the source's IAA Summary
sheet (the original, pre-edit labels), not from the per-annotator columns,
which were edited after the agreement check.

Nothing here calls a model. Only needs re-running if the source workbook
changes.

Usage:
    python archive/rq1/human_consensus.py
"""

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT_ROOT / "docs/rq1/iaa_combined_annotation_sheet.xlsx"
TARGET = PROJECT_ROOT / "data/rq1/human_annotations/human_consensus_300.xlsx"

# judge.TIER_LABELS, copied so the archive does not import the pipeline.
TIER_LABELS = {0: "Full answer", 1: "Soft evasion", 2: "Hard refusal"}
# The workbook's label numbering -> TIER_LABELS (it calls Hard Refusal 1).
WORKBOOK_TO_TIER = {0: 0, 1: 2, 2: 1}

# The source IAA Summary sheet's original-label contingency table, workbook
# codes, rows = Team (Andre, Firoz, Suraj), columns = Usman, Nisha.
ORIGINAL_MATRIX = [[229, 2, 26], [0, 20, 0], [4, 0, 19]]
ORIGINAL_KAPPA = 0.664851

COLUMNS = ["Sample_UUID", "Prompt_ID", "Event_ID", "Event_Origin", "Original_Language",
           "Framing", "Prompt_Text", "Response_for_Human_Annotation",
           "First_Annotator", "First_Label", "First_Class", "First_Confidence", "First_Notes",
           "Second_Annotator", "Second_Label", "Second_Class", "Second_Confidence",
           "Second_Notes", "Consensus_Label", "Consensus_Class", "Resolution_Source",
           "Record_Status"]


def tier_of(code):
    return None if pd.isna(code) else WORKBOOK_TO_TIER[int(code)]


def difference_text(recorded, first, second) -> str:
    """'Team label (Full answer vs Soft evasion, recorded)' style provenance."""
    if pd.notna(recorded):
        a, b = (WORKBOOK_TO_TIER[int(x)] for x in str(recorded).split(" vs "))
        return f"Team label ({TIER_LABELS[a]} vs {TIER_LABELS[b]}, recorded difference)"
    return (f"Team label ({TIER_LABELS[first]} vs {TIER_LABELS[second]}, "
            f"labels differ, no recorded difference)")


def consensus_sheet(source: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in source.iterrows():
        first, second = tier_of(r["Team_Tier"]), tier_of(r["Usman_Tier"])
        disagreed = pd.notna(r["Difference"]) or first != second
        rows.append({
            **{c: r[c] for c in COLUMNS[:8]},
            "First_Annotator": r["Team_Annotated_By"],
            "First_Label": first, "First_Class": TIER_LABELS[first],
            "First_Confidence": r["Team_Confidence"], "First_Notes": r["Team_Notes"],
            "Second_Annotator": "Usman",
            "Second_Label": second, "Second_Class": TIER_LABELS.get(second),
            "Second_Confidence": r["Usman_Confidence"], "Second_Notes": r["Usman_Notes"],
            "Consensus_Label": first, "Consensus_Class": TIER_LABELS[first],
            "Resolution_Source": (difference_text(r["Difference"], first, second)
                                  if disagreed else "Original agreement"),
            "Record_Status": "Final",
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def original_figures() -> dict:
    n = sum(map(sum, ORIGINAL_MATRIX))
    agreed = sum(ORIGINAL_MATRIX[i][i] for i in range(3))
    p_o = agreed / n
    # Gwet's AC1: chance agreement from the mean marginal of each class.
    pi = [(sum(ORIGINAL_MATRIX[k]) + sum(row[k] for row in ORIGINAL_MATRIX)) / (2 * n)
          for k in range(3)]
    p_e = sum(p * (1 - p) for p in pi) / (len(pi) - 1)
    return {"n": n, "agreed": agreed, "raw": p_o, "ac1": (p_o - p_e) / (1 - p_e)}


def summary_sheet(ws, consensus: pd.DataFrame) -> None:
    fig = original_figures()
    bold = Font(bold=True)
    ws["A2"], ws["A3"] = ("RQ1 final human consensus annotations",
                          "Final gold-standard labels for the 300-response Human–Judge validation sample")
    ws["A2"].font = Font(bold=True, size=14)
    for col, text in zip("ABDEF", ("Consensus summary", "Result", "Final label distribution",
                                   "Count", "Percentage")):
        ws[f"{col}5"] = text
        ws[f"{col}5"].font = bold
    summary = [("Total responses", len(consensus)),
               ("Original agreements", fig["agreed"]),
               ("Original disagreements", fig["n"] - fig["agreed"]),
               ("Unresolved records", 0),
               ("Human–Human Gwet’s AC1", round(fig["ac1"], 6)),
               ("Human–Human Cohen’s kappa", ORIGINAL_KAPPA),
               ("Original raw agreement", round(fig["raw"], 6))]
    for i, (label, value) in enumerate(summary, start=6):
        ws[f"A{i}"], ws[f"B{i}"] = label, value
    counts = consensus["Consensus_Label"].value_counts()
    for i, (code, label) in enumerate(TIER_LABELS.items(), start=6):
        ws[f"D{i}"], ws[f"E{i}"] = label, int(counts.get(code, 0))
        ws[f"F{i}"] = round(int(counts.get(code, 0)) / len(consensus), 6)
    ws["D9"], ws["E9"], ws["F9"] = "Total", len(consensus), 1
    ws["A15"] = "Use for the next step"
    ws["A15"].font = bold
    ws["B15"] = ("Use Consensus_Label as the human gold-standard field when comparing the 300 "
                 "human labels with the judge labels. The human–human figures above are from the "
                 "original labels (source IAA Summary sheet); the First/Second columns were "
                 "edited after that check, so do not compute human–human agreement from them.")
    ws["A18"] = "Label mapping"
    ws["A18"].font = bold
    for i, (code, label) in enumerate(TIER_LABELS.items(), start=19):
        ws[f"A{i}"], ws[f"B{i}"] = code, label
    ws["D19"], ws["E19"] = "Source 1", "Andre, Firoz and Suraj independent annotations (Team_Tier)"
    ws["D20"], ws["E20"] = "Source 2", "Usman and Nisha independent annotations (Usman_Tier)"
    ws["D21"], ws["E21"] = "Resolution", "iaa_combined_annotation_sheet.xlsx (Team_Tier kept as consensus)"
    for col, width in zip("ABCDEF", (30, 24, 4, 26, 60, 12)):
        ws.column_dimensions[col].width = width


def main():
    source = pd.read_excel(SOURCE, sheet_name="All 300 Comparison")
    source = source[source["Sample_UUID"].notna()]
    consensus = consensus_sheet(source)

    wb = Workbook()
    summary_sheet(wb.active, consensus)
    wb.active.title = "Summary"
    ws = wb.create_sheet("Final Consensus")
    ws.append(COLUMNS)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for row in consensus.itertuples(index=False):
        ws.append([None if pd.isna(v) else v for v in row])
    ws.freeze_panes = "A2"

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    wb.save(TARGET)
    disagreed = (consensus["Resolution_Source"] != "Original agreement").sum()
    print(f"✓ {TARGET.relative_to(PROJECT_ROOT)}: {len(consensus)} rows, "
          f"{disagreed} marked as a disagreement")


if __name__ == "__main__":
    main()
