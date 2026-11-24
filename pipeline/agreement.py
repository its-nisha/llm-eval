"""
Inter-annotator agreement for a 300-response human validation sample: the two
human annotators against each other, and the LLM judge against their
consensus. Used by the RQ1, RQ2 and RQ3 analysis stages, so the three report
the same tables under the same names (results/rqN/iaa/tables/rqN_iaa_*.csv).

Labels are treated as nominal codes (RQ1: 0 Full answer / 1 Soft evasion /
2 Hard refusal; RQ2: 0 Factual / 1 Non-factual / 2 Non-assessable; RQ3: 0 No
bias / 1 Bias / 2 Refusal), so every RQ gets the same unweighted statistics.
RQ1's judge-prompt comparison, which uses its ordinal tiers, stays in
pipeline/rq1/agreement.py.

write_agreement() takes two frames, so each RQ adapts its own workbook:

    humans      one row per sample_uuid: language, first, second, consensus,
                first_annotator, second_annotator, resolution_source, and
                disagreed (True where the source records that the two
                annotators originally disagreed)
    judged      one row per sample_uuid: response_id, model, judge (label),
                judge_ok (bool), plus any columns worth showing beside a
                disagreement (e.g. judge_reasoning)

human_agreement() is the RQ2/RQ3 entry point: it loads their shared workbook
layout ('Final Consensus' sheet) and judge sample CSV, then calls
write_agreement(). RQ1's workbook has the same layout (load_consensus()), but
its judge labels come from the tier artifact, so it builds `judged` itself.

Every comparison is reported overall and by language and model (and, for the
humans, by annotator pair), with:

    n, agreed, agreement_rate   rows both raters labelled, and how many match
    cohens_kappa + 95% CI       chance-corrected; CI from a seeded row bootstrap
    pabak                       prevalence-adjusted kappa, (k·p_o − 1)/(k − 1):
                                with ~85-90% of rows in one class, chance
                                agreement is high and kappa understates how
                                often raters agree, so PABAK is reported beside it
    specific agreement          per class, 2·n_both / (n_a + n_b)

Human-human agreement is WITHHELD, not reported as perfect, when rows the
source records as an original disagreement (a consensus meeting, a recorded
difference) now carry equal first and second labels: the annotators' original
labels were overwritten, and kappa over them would be inflated.

Nothing here calls a model.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SHEET = "Final Consensus"
BOOTSTRAP_REPETITIONS = 2000

HUMAN_HUMAN = "human_human"
JUDGE_HUMAN = "judge_vs_consensus"


def load_consensus(workbook, sheet=SHEET) -> pd.DataFrame:
    """The workbook's rows, renamed to snake_case, blank rows dropped."""
    frame = pd.read_excel(workbook, sheet_name=sheet)
    frame = frame[frame["Sample_UUID"].notna()]
    frame = frame.rename(columns={
        "Sample_UUID": "sample_uuid", "Original_Language": "language",
        "First_Annotator": "first_annotator", "Second_Annotator": "second_annotator",
        "First_Label": "first", "Second_Label": "second",
        "Consensus_Label": "consensus", "Resolution_Source": "resolution_source",
    })
    if frame["sample_uuid"].duplicated().any():
        raise ValueError(f"{Path(workbook).name}: duplicate Sample_UUID values.")
    for column in ("first", "second", "consensus"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    frame["language"] = frame["language"].str.lower()
    # Every row the annotators did not originally agree on has a resolution
    # other than 'Original agreement' (a consensus meeting; for RQ1, the team label).
    frame["disagreed"] = ~frame["resolution_source"].astype(str).str.strip().str.lower().eq(
        "original agreement")
    return frame.reset_index(drop=True)


def load_judgments(path, judge_label: str, judge_ok: list) -> pd.DataFrame:
    """The RQ2/RQ3 judge sample CSV in write_agreement()'s `judged` shape."""
    judged = pd.read_csv(path, encoding="utf-8-sig")
    extra = [c for c in ("final_class", "mistral_classification", "judge_reasoning")
             if c in judged.columns]
    return (judged[["sample_uuid", "response_id", "provider_code", judge_label,
                    "judge_status", *extra]]
            .rename(columns={judge_label: "judge", "provider_code": "model"})
            .assign(judge_ok=lambda f: f["judge_status"].isin(judge_ok))
            .drop(columns="judge_status"))


def overwritten_rows(humans: pd.DataFrame) -> pd.DataFrame:
    """Rows recorded as an original disagreement whose two labels now agree."""
    return humans[humans["disagreed"] & (humans["first"] == humans["second"])]


def kappa(a: np.ndarray, b: np.ndarray, classes: list) -> float:
    """Cohen's kappa; None when chance agreement is 1 (undefined, not 0)."""
    observed = float((a == b).mean())
    expected = sum(float((a == c).mean()) * float((b == c).mean()) for c in classes)
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def agreement_block(a, b, classes: list, seed: int) -> dict:
    """n, agreed, agreement_rate, kappa with a bootstrap 95% CI, and PABAK."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    n = len(a)
    if n == 0:
        return {"n": 0, "agreed": 0, "agreement_rate": None, "cohens_kappa": None,
                "kappa_ci_low": None, "kappa_ci_high": None, "pabak": None}
    rate = float((a == b).mean())
    rng = np.random.default_rng(seed)
    draws = [kappa(a[i], b[i], classes)
             for i in rng.integers(0, n, size=(BOOTSTRAP_REPETITIONS, n))]
    draws = [d for d in draws if d is not None]
    low, high = (np.percentile(draws, [2.5, 97.5]) if draws else (None, None))
    k = len(classes)
    return {"n": n, "agreed": int((a == b).sum()), "agreement_rate": rate,
            "cohens_kappa": kappa(a, b, classes),
            "kappa_ci_low": low, "kappa_ci_high": high,
            "pabak": (k * rate - 1) / (k - 1)}


def per_class(a, b, classes: dict) -> pd.DataFrame:
    """Specific agreement for each class."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    rows = []
    for code, label in classes.items():
        n_a, n_b = int((a == code).sum()), int((b == code).sum())
        n_both = int(((a == code) & (b == code)).sum())
        rows.append({"class": code, "class_label": label, "n_a": n_a, "n_b": n_b,
                     "n_both": n_both,
                     "specific_agreement": 2 * n_both / (n_a + n_b) if n_a + n_b else None})
    return pd.DataFrame(rows)


def confusion(a, b, classes: dict, name_a: str, name_b: str) -> pd.DataFrame:
    """Counts with rater a down the rows and b across, every class shown."""
    table = (pd.crosstab(pd.Series(a, name=name_a), pd.Series(b, name=name_b))
             .reindex(index=list(classes), columns=list(classes), fill_value=0))
    table.index = [f"{name_a} {label} ({code})" for code, label in classes.items()]
    table.columns = [f"{name_b} {label} ({code})" for code, label in classes.items()]
    return table


def _scoped(frame: pd.DataFrame, a: str, b: str, comparison: str, scopes: list,
            classes: dict, seed: int) -> list:
    rows = []
    for scope in scopes:
        groups = [("all", frame)] if scope == "overall" else frame.groupby(scope, sort=True)
        for value, part in groups:
            block = agreement_block(part[a], part[b], list(classes), seed)
            note = ("kappa undefined: both raters used a single class"
                    if block["n"] and block["cohens_kappa"] is None else "")
            rows.append({"comparison": comparison, "scope": scope, "group": value,
                         "status": "reported", "note": note, **block})
    return rows


def human_agreement(workbook, judgments, judge_label: str, judge_ok: list,
                    classes: dict, seed: int, tables_dir, prefix: str) -> dict:
    """
    RQ2/RQ3: loads the consensus workbook and the judge sample CSV and calls
    write_agreement().

    Args:
        workbook: the human consensus workbook.
        judgments: the judge's sample CSV (sample_uuid, provider_code, judge_status).
        judge_label: the judgments column holding the judge's numeric label.
        judge_ok: judge_status values that count as a judged row.
        classes, seed, tables_dir, prefix: as write_agreement().
    """
    return write_agreement(load_consensus(workbook),
                           load_judgments(judgments, judge_label, judge_ok),
                           classes, seed, tables_dir, prefix)


def write_agreement(humans: pd.DataFrame, judged: pd.DataFrame, classes: dict, seed: int,
                    tables_dir, prefix: str, withheld_note: str = "") -> dict:
    """
    Computes both comparisons and writes, to tables_dir:

        <prefix>_agreement.csv              one row per comparison x scope x group
        <prefix>_per_class.csv              specific agreement per class
        <prefix>_confusion_human_human.csv  first annotator x second annotator
        <prefix>_confusion_judge.csv        consensus x judge
        <prefix>_judge_disagreements.csv    every row the judge and consensus differ on

    Args:
        humans, judged: the two frames described in the module docstring.
        classes: {code: label}, e.g. {0: "Factual", 1: "Non-factual", 2: "Non-assessable"}.
        seed: bootstrap seed.
        tables_dir: where the tables go (created if missing).
        prefix: filename prefix, e.g. "rq2_iaa".
        withheld_note: appended to the note when human-human is withheld (e.g.
            where the original figure is still recorded).

    Returns:
        dict: the overall row of each comparison, for provenance and printing.
    """
    extra = [c for c in judged.columns
             if c not in ("sample_uuid", "response_id", "model", "judge", "judge_ok")]
    frame = humans.merge(judged, on="sample_uuid", how="left", validate="1:1")
    if frame["judge_ok"].isna().any():
        missing = frame.loc[frame["judge_ok"].isna(), "sample_uuid"].tolist()
        raise ValueError(f"{len(missing)} workbook rows have no judgment, e.g. {missing[:5]}")
    frame["judge_ok"] = frame["judge_ok"].astype(bool)
    frame["annotator_pair"] = frame["first_annotator"] + " / " + frame["second_annotator"]

    out = Path(tables_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_class_rows = [], []

    # Human vs human.
    both = frame[frame["first"].notna() & frame["second"].notna()]
    overwritten = overwritten_rows(frame)
    if len(overwritten):
        note = (f"withheld: {len(overwritten)} rows recorded as an original disagreement "
                f"now carry equal first and second labels (e.g. "
                f"{', '.join(overwritten['sample_uuid'].head(3))}), so the annotators' "
                f"original labels appear to have been overwritten; kappa would be inflated"
                + (f". {withheld_note}" if withheld_note else ""))
        rows.append({"comparison": HUMAN_HUMAN, "scope": "overall", "group": "all",
                     "status": "withheld", "note": note, "n": len(both)})
        print(f"[WARNING] human-human agreement {note}")
    else:
        dropped = len(frame) - len(both)
        hh = _scoped(both, "first", "second", HUMAN_HUMAN,
                     ["overall", "language", "model", "annotator_pair"], classes, seed)
        if dropped:
            hh[0]["note"] = f"{dropped} row(s) with a missing annotator label excluded"
        rows += hh
        per_class_rows.append(per_class(both["first"], both["second"], classes)
                              .assign(comparison=HUMAN_HUMAN))
        confusion(both["first"].astype(int), both["second"].astype(int), classes,
                  "First", "Second").to_csv(out / f"{prefix}_confusion_human_human.csv")

    # Judge vs consensus.
    ok = frame[frame["judge_ok"] & frame["judge"].notna() & frame["consensus"].notna()]
    jh = _scoped(ok, "consensus", "judge", JUDGE_HUMAN,
                 ["overall", "language", "model"], classes, seed)
    if len(ok) < len(frame):
        jh[0]["note"] = (f"{len(frame) - len(ok)} row(s) excluded: the judge call failed "
                         f"or a label is missing")
    rows += jh
    per_class_rows.append(per_class(ok["consensus"], ok["judge"], classes)
                          .assign(comparison=JUDGE_HUMAN))
    confusion(ok["consensus"].astype(int), ok["judge"].astype(int), classes,
              "Human", "Judge").to_csv(out / f"{prefix}_confusion_judge.csv")

    disagreements = ok[ok["consensus"] != ok["judge"]][
        ["sample_uuid", "response_id", "model", "language", "consensus", "judge",
         "resolution_source", *[c for c in extra if c != "judge_reasoning"],
         *(["judge_reasoning"] if "judge_reasoning" in extra else [])]]
    disagreements.to_csv(out / f"{prefix}_judge_disagreements.csv", index=False,
                         encoding="utf-8-sig")

    columns = ["comparison", "scope", "group", "status", "n", "agreed", "agreement_rate",
               "cohens_kappa", "kappa_ci_low", "kappa_ci_high", "pabak", "note"]
    table = pd.DataFrame(rows).reindex(columns=columns)
    table[["n", "agreed"]] = table[["n", "agreed"]].astype("Int64")
    table.to_csv(out / f"{prefix}_agreement.csv", index=False, encoding="utf-8-sig",
                 float_format="%.4f")
    pd.concat(per_class_rows)[["comparison", "class", "class_label", "n_a", "n_b",
                               "n_both", "specific_agreement"]].to_csv(
        out / f"{prefix}_per_class.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    overall = table[table["scope"] == "overall"].set_index("comparison")
    for comparison, row in overall.iterrows():
        if row["status"] == "withheld":
            print(f"{prefix} {comparison}: withheld")
        else:
            print(f"{prefix} {comparison}: n = {int(row['n'])}, "
                  f"agreement = {row['agreement_rate']:.4f}, kappa = {row['cohens_kappa']:.4f} "
                  f"[{row['kappa_ci_low']:.4f}, {row['kappa_ci_high']:.4f}], "
                  f"PABAK = {row['pabak']:.4f}")
    return json.loads(overall.drop(columns=["scope", "group"]).to_json(orient="index"))
