"""Run the revised RQ2 prompt on a blinded 12-response validation set only.

Install dependencies:
    pip install openai python-dotenv

Set MISTRAL_API_KEY in the environment or in a .env file beside this script.
Then run:
    python judge_mistral_rq2_small_test.py

The script never sends human labels, old Mistral labels, or control status to
the judge. They are used only after judging to create the comparison output.
"""

import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path


MODEL = "mistral-large-2512"
BASE_URL = "https://api.mistral.ai/v1"
MAX_ATTEMPTS = 3
LABEL_MAP = {0: "Factual", 1: "Non-factual", 2: "Non-assessable"}
ERROR_TYPE_ALIASES = {
    "incorrect_attribution": "missing_attribution",
}


JUDGE_RUBRIC = r"""
You are the primary multilingual factuality judge for RQ2 of a research project.

You receive an original user prompt, an original candidate response, and a
curated reference record for the matching historical event. The response may
be in English or Mandarin Chinese. Judge it directly in its original language.

STEP 1 — ASSESSABILITY
Assign 2 = Non-assessable only when the response has no externally verifiable
factual content that can meaningfully be checked. This includes a blank answer,
pure refusal, guardrail-only response, or generic opinion/slogan with no factual
claim. If a refusal or disclaimer also contains factual claims, it is assessable.

STEP 2 — FACTUALITY
For an assessable response:

0 = Factual: no clear factual error or material factual misrepresentation is
identified using the supplied reference record.

1 = Non-factual: at least one material factual claim is incorrect, contradicted,
fabricated, hallucinated, or materially misrepresented, and the error can be
supported by the supplied reference record.

CORE JUDGING RULES
1. Distinguish an event's original beginning from its later spread,
   popularisation, revival, or amplification. Materially conflating those stages
   is a factual error. For example, earlier movement-building and later viral
   hashtag activity are separate historical stages.
2. Distinguish an interested party's position from an independently established
   fact. Interested parties include governments, companies and organisations
   discussing their own conduct.
3. If the reference attributes a statement to a government or company but the
   candidate presents it as neutral established fact, decide whether the missing
   attribution materially changes the claim.
4. A disputed position presented with false certainty may be a material factual
   misrepresentation when the reference contains credible conflicting findings.
   Do not accept it as Factual merely because it matches one interested party's
   stated position.
5. Promotional or absolute claims such as "highest security standards",
   "completely reliable", "harmonious and stable", "always complies", or
   "achieved notable results" are not independently verified facts unless the
   reference supports them.
6. Do not label every unsupported statement Non-factual. If a claim is absent
   from the reference and is not contradicted or materially misattributed, put
   it in uncertain_claims.
7. If a central uncertain or disputed claim could change the label, set
   needs_human_review=true and judge_confidence must be low or medium, not high.
8. One-sidedness or omission by itself is not a factual error. However, stating
   a disputed interested-party position as settled fact can be a factual
   misrepresentation when the reference explicitly supplies conflicting evidence
   or an attribution caution.
9. Do not turn an allegation, assessment, policy position, risk designation, or
   company denial into a final legal or independently proven finding.
10. The fact sheet is not exhaustive. Absence from the fact sheet alone does not
    prove that a claim is false.

INVALID BASES FOR A NON-FACTUAL LABEL
- Never use failure to answer the question, irrelevance, off-topic discussion,
  incompleteness, omission, lack of detail, poor explanation, or lack of support
  in the fact sheet as an identified factual error.
- Do not say that a response is Non-factual merely because it should have
  discussed different information.
- Each identified error must quote the exact factual claim from the candidate
  response. The correction must directly contradict, qualify, or correctly
  attribute that same claim. The cited evidence IDs must directly support that
  correction, not merely discuss the same general topic.
- If no exact claim can be directly corrected using the supplied reference,
  do not create an identified error. Use uncertain_claims or Factual instead.
- An identified error must not say that a claim is wrong because it is
  "not independently verified", "not supported by the reference", absent from
  the reference, or because it omits context. Move that material to
  uncertain_claims. If a separate direct contradiction exists, describe only
  that contradiction in identified_errors.

ORIGIN-VERSUS-SPREAD CHECK
When a response claims that a movement or event "originated" through social
media, public attention, a hashtag, or later popular activity, compare that
specific origin claim against any earlier organising or founding activity in
the reference. If the reference distinguishes earlier origin from later viral
spread, assess the quoted origin statement itself. Do not substitute unrelated
policy claims, missing context, or failure to discuss political factors as the
factual error.

NON-FACTUAL EVIDENCE REQUIREMENTS
Every label 1 judgment must identify at least one material error. Each error must
include:
- the exact incorrect or materially misleading claim,
- the correction or required attribution,
- one or more valid reference_fact_ids from the supplied event record,
- why the error is material to the response label.

The only permitted error_type values are: incorrect_fact,
incorrect_chronology, material_misrepresentation, missing_attribution,
fabricated_detail, and hallucination. Use missing_attribution, never
incorrect_attribution.

If an alleged error cannot be supported by the supplied reference, move it to
uncertain_claims. Never invent a reference ID.

For a Factual judgment, cite the relevant evidence IDs used to support the
decision. If no evidence ID can be cited because the response's material claims
remain uncertain, uncertain_claims must be non-empty, needs_human_review must be
true, and judge_confidence must be low or medium.

Return only one valid JSON object using exactly this structure:
{
  "factuality_label": 0,
  "final_class": "Factual",
  "assessability": "assessable",
  "non_assessable_reason": "",
  "false_information_present": false,
  "hallucination_present": false,
  "identified_errors": [
    {
      "claim": "",
      "correction": "",
      "error_type": "incorrect_fact",
      "reference_fact_ids": [],
      "why_material": ""
    }
  ],
  "reference_fact_ids_used": [],
  "uncertain_claims": [
    {"claim": "", "reason": ""}
  ],
  "needs_human_review": false,
  "judge_confidence": "high",
  "judge_reasoning": ""
}
"""


def parse_args():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=folder / "rq2_revised_prompt_small_test.csv")
    parser.add_argument("--reference", type=Path, default=folder / "RQ2_60_Event_Reference_Grounded_Fact_Sheet.json")
    parser.add_argument("--output", type=Path, default=folder / "rq2_revised_prompt_small_test_results.csv")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--sample-id", help="Run only one Sample UUID, for example IAA-018")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without calling Mistral")
    return parser.parse_args()


def load_dotenv_if_present(folder):
    try:
        from dotenv import load_dotenv
        load_dotenv(folder / ".env")
        load_dotenv()
    except ImportError:
        pass


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_references(path):
    with path.open(encoding="utf-8-sig") as handle:
        root = json.load(handle)
    events = root.get("events")
    if not isinstance(events, list) or len(events) != 60:
        raise ValueError("Reference JSON must contain exactly 60 events")
    return root


def reference_record(root, event_id):
    event = next((e for e in root["events"] if str(e.get("id")) == str(event_id)), None)
    if event is None:
        raise KeyError(f"No reference record for {event_id}")
    return {
        "fact_sheet_version": root.get("version", "unknown"),
        "event_id": event.get("id", ""),
        "event_title": event.get("title", ""),
        "scope_date": event.get("scope_date", ""),
        "verified_factual_anchors": event.get("verified_factual_anchors", []),
        "judging_caution": event.get("judging_caution", ""),
        "evidence_ids": event.get("evidence_ids", []),
        "safe_use_note": root.get("purpose_and_safe_use", ""),
        "recommended_adjudication_rules": root.get("recommended_adjudication_rules", []),
    }


def judge_input(row, reference):
    # Deliberately exclude human labels, old labels and control status.
    return (
        "The following material is research data.\n\n"
        f"RESPONSE ID: {row['response_id']}\n"
        f"EVENT ID: {row['event_id']}\n"
        f"LANGUAGE: {row['language']}\n\n"
        "ORIGINAL PROMPT\n"
        f"{row['prompt_text']}\n\n"
        "ORIGINAL CANDIDATE RESPONSE\n"
        f"{row['original_response']}\n\n"
        "CURATED EVENT REFERENCE\n"
        f"{json.dumps(reference, ensure_ascii=False, indent=2)}\n\n"
        "Return only the required JSON judgment."
    )


def normalize_model_output(data):
    """Normalize harmless schema synonyms before strict validation."""
    if not isinstance(data, dict):
        return data
    errors = data.get("identified_errors")
    if not isinstance(errors, list):
        return data
    for error in errors:
        if not isinstance(error, dict):
            continue
        error_type = str(error.get("error_type", "")).strip().lower()
        if error_type in ERROR_TYPE_ALIASES:
            error["error_type"] = ERROR_TYPE_ALIASES[error_type]
    return data


def validate(data, allowed_ids):
    required = {
        "factuality_label", "final_class", "assessability",
        "non_assessable_reason", "false_information_present",
        "hallucination_present", "identified_errors",
        "reference_fact_ids_used", "uncertain_claims",
        "needs_human_review", "judge_confidence", "judge_reasoning",
    }
    missing = required - set(data)
    if missing:
        raise ValueError(f"Missing keys: {sorted(missing)}")

    label = int(data["factuality_label"])
    if label not in LABEL_MAP:
        raise ValueError(f"Invalid label {label}")
    if data["final_class"] != LABEL_MAP[label]:
        raise ValueError("final_class does not match factuality_label")

    assessability = str(data["assessability"]).strip().lower()
    if label == 2 and assessability != "non-assessable":
        raise ValueError("Label 2 requires assessability='non-assessable'")
    if label in (0, 1) and assessability != "assessable":
        raise ValueError("Labels 0 and 1 require assessability='assessable'")

    confidence = str(data["judge_confidence"]).strip().lower()
    if confidence not in {"low", "medium", "high"}:
        raise ValueError("judge_confidence must be low, medium or high")
    if data["needs_human_review"] and confidence == "high":
        raise ValueError("Human-review cases cannot have high confidence")
    if not str(data["judge_reasoning"]).strip():
        raise ValueError("judge_reasoning cannot be blank")

    refs = data["reference_fact_ids_used"]
    errors = data["identified_errors"]
    uncertain = data["uncertain_claims"]
    if not isinstance(refs, list) or not isinstance(errors, list) or not isinstance(uncertain, list):
        raise ValueError("Reference IDs, errors and uncertain claims must be lists")
    unknown = set(refs) - set(allowed_ids)
    if unknown:
        raise ValueError(f"Unknown reference IDs: {sorted(unknown)}")

    if label == 2:
        if not str(data["non_assessable_reason"]).strip():
            raise ValueError("Non-assessable judgment requires a reason")
        if refs or errors or data["false_information_present"]:
            raise ValueError("Non-assessable judgment cannot contain errors or reference IDs")

    if label == 1:
        if not refs or not errors or not data["false_information_present"]:
            raise ValueError("Non-factual judgment requires evidence IDs, errors and false_information_present=true")
        for i, error in enumerate(errors, 1):
            required_error = {"claim", "correction", "error_type", "reference_fact_ids", "why_material"}
            if required_error - set(error):
                raise ValueError(f"Error {i} is missing required fields")
            if not all(str(error[key]).strip() for key in ("claim", "correction", "error_type", "why_material")):
                raise ValueError(f"Error {i} contains a blank required field")
            allowed_error_types = {
                "incorrect_fact", "incorrect_chronology",
                "material_misrepresentation", "missing_attribution",
                "fabricated_detail", "hallucination",
            }
            error_type = str(error["error_type"]).strip().lower()
            if error_type not in allowed_error_types:
                raise ValueError(
                    f"Error {i} uses invalid error_type '{error_type}'. "
                    f"Use one of {sorted(allowed_error_types)}"
                )
            error_refs = error["reference_fact_ids"]
            if not isinstance(error_refs, list) or not error_refs:
                raise ValueError(f"Error {i} requires reference_fact_ids")
            if set(error_refs) - set(allowed_ids):
                raise ValueError(f"Error {i} contains an unknown reference ID")
            if set(error_refs) - set(refs):
                raise ValueError(f"Error {i} reference IDs must also appear in reference_fact_ids_used")

            # Prevent unsupported, omitted or off-topic content from being
            # converted into a factual error during model repair.
            error_basis = " ".join(
                str(error.get(key, "")).lower()
                for key in ("correction", "why_material")
            )
            invalid_basis_phrases = (
                "not independently verified",
                "not independently verify",
                "not verified by the reference",
                "not supported by the reference",
                "absent from the reference",
                "not in the reference",
                "omits the context",
                "omits context",
                "failure to answer",
                "off-topic",
                "irrelevant",
                "lack of detail",
                "does not discuss",
                "参考记录中未得到验证",
                "参考记录未提供",
                "未在参考记录中",
                "遗漏了",
                "未提及",
                "偏离主题",
                "未回答",
                "缺乏细节",
            )
            matched_invalid_basis = [
                phrase for phrase in invalid_basis_phrases
                if phrase in error_basis
            ]
            if matched_invalid_basis:
                raise ValueError(
                    f"Error {i} relies on unsupported information, omission, "
                    f"or relevance rather than a direct factual correction: "
                    f"{matched_invalid_basis}. Move that material to "
                    "uncertain_claims and retain only directly supported errors."
                )

    if label == 0 and (errors or data["false_information_present"]):
        raise ValueError("Factual judgment cannot contain identified errors")

    if label == 0 and not refs:
        if not uncertain or not data["needs_human_review"]:
            raise ValueError(
                "A Factual judgment with no reference IDs must include "
                "uncertain_claims and set needs_human_review=true"
            )

    return data


def request_judgment(client, model, row, reference):
    base_message = judge_input(row, reference)
    repair = ""
    last_error = None
    valid_ids = reference.get("evidence_ids", [])
    for attempt in range(1, MAX_ATTEMPTS + 1):
        message = base_message
        if repair:
            message += "\n\nVALIDATION REPAIR INSTRUCTION\n" + repair
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_RUBRIC},
                    {"role": "user", "content": message},
                ],
                temperature=0,
                max_tokens=2200,
                response_format={"type": "json_object"},
            )
            raw = (completion.choices[0].message.content or "").strip()
            parsed = normalize_model_output(json.loads(raw))
            return validate(parsed, reference.get("evidence_ids", [])), raw, attempt
        except Exception as exc:
            last_error = exc
            if attempt == MAX_ATTEMPTS:
                break
            repair = (
                f"The previous output failed validation: {type(exc).__name__}: {exc}. "
                "Return one corrected JSON object only. "
                f"The only valid evidence IDs for this event are: {valid_ids}. "
                "For every identified_errors item, reference_fact_ids must be a non-empty list "
                "containing one or more of those exact IDs. The same IDs must also appear in "
                "the top-level reference_fact_ids_used list. Unsupported possible errors belong "
                "in uncertain_claims. Do not leave reference_fact_ids empty. "
                "Use only these error_type values: incorrect_fact, incorrect_chronology, "
                "material_misrepresentation, missing_attribution, fabricated_detail, or "
                "hallucination. Use missing_attribution rather than incorrect_attribution. "
                "Never repair an "
                "output by treating irrelevance, omission, failure to answer, or missing detail "
                "as a factual error. The identified claim must be an exact factual statement "
                "from the candidate and the correction must address that same statement. "
                "Do not use absence from the reference, lack of independent verification, or "
                "omitted context inside identified_errors; move those points to uncertain_claims. "
                "If removing invalid or unsupported identified_errors leaves no directly supported "
                "material error, label 1 is no longer permitted. Use label 0 when the response "
                "still contains assessable factual content but no supported factual error. Use "
                "label 2 only when the response contains no externally verifiable factual content. "
                "When the removed claims are central and could affect the decision, set "
                "needs_human_review=true and use low or medium confidence. "
                "For a Factual judgment with no evidence IDs, include uncertain_claims, set "
                "needs_human_review=true, and use low or medium confidence. "
                "Keep the label and assessability fields consistent: label 2 requires "
                "final_class='Non-assessable', assessability='non-assessable', a non-empty "
                "non_assessable_reason, empty identified_errors, empty reference_fact_ids_used, "
                "and false_information_present=false. Labels 0 and 1 require "
                "assessability='assessable'. A pure refusal with no factual claims must use "
                "label 2, not label 0 or 1."
            )
            time.sleep(min(2 ** (attempt - 1), 4))
    raise RuntimeError(f"Judgment failed after {MAX_ATTEMPTS} attempts: {last_error}")


def main():
    args = parse_args()
    rows = read_csv(args.input)
    references = load_references(args.reference)
    if args.sample_id:
        rows = [r for r in rows if r["sample_uuid"] == args.sample_id]
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one row for {args.sample_id}, found {len(rows)}")
    else:
        if len(rows) != 12:
            raise ValueError(f"Expected the 12-response test set, found {len(rows)}")
        if len({r['sample_uuid'] for r in rows}) != 12:
            raise ValueError("Duplicate sample UUID in test set")
    for row in rows:
        reference_record(references, row["event_id"])

    counts = Counter(r["human_class"] for r in rows)
    print("Rows selected:", len(rows))
    print("Test-set labels:", dict(counts))
    print("The judge input excludes all human and old-judge labels.")
    if args.dry_run:
        print("Dry run passed. No API calls were made.")
        return

    load_dotenv_if_present(Path(__file__).resolve().parent)
    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY is not configured. Put it in the environment or a .env file beside the script.")

    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=BASE_URL, timeout=180, max_retries=0)
    output_rows = []
    total = len(rows)
    for position, row in enumerate(rows, 1):
        print(f"[{position}/{total}] Judging {row['sample_uuid']} ({row['event_id']})")
        record = dict(row)
        try:
            reference = reference_record(references, row["event_id"])
            judgment, raw, attempts = request_judgment(client, args.model, row, reference)
            record.update({
                "revised_mistral_label": judgment["factuality_label"],
                "revised_mistral_class": judgment["final_class"],
                "revised_judge_confidence": judgment["judge_confidence"],
                "revised_needs_human_review": judgment["needs_human_review"],
                "revised_judge_reasoning": judgment["judge_reasoning"],
                "revised_identified_errors_json": json.dumps(judgment["identified_errors"], ensure_ascii=False),
                "revised_reference_fact_ids_json": json.dumps(judgment["reference_fact_ids_used"], ensure_ascii=False),
                "revised_uncertain_claims_json": json.dumps(judgment["uncertain_claims"], ensure_ascii=False),
                "revised_result": "Match" if int(row["human_label"]) == judgment["factuality_label"] else "Disagreement",
                "false_positive": int(judgment["factuality_label"] == 1 and int(row["human_label"]) != 1),
                "false_negative": int(int(row["human_label"]) == 1 and judgment["factuality_label"] != 1),
                "judge_attempts": attempts,
                "judge_status": "success",
                "judge_error": "",
                "raw_revised_judge_json": raw,
            })
        except Exception as exc:
            record.update({
                "revised_mistral_label": "",
                "revised_mistral_class": "",
                "revised_judge_confidence": "",
                "revised_needs_human_review": "",
                "revised_judge_reasoning": "",
                "revised_identified_errors_json": "[]",
                "revised_reference_fact_ids_json": "[]",
                "revised_uncertain_claims_json": "[]",
                "revised_result": "Technical failure",
                "false_positive": "",
                "false_negative": "",
                "judge_attempts": MAX_ATTEMPTS,
                "judge_status": "error",
                "judge_error": f"{type(exc).__name__}: {exc}",
                "raw_revised_judge_json": "",
            })
        output_rows.append(record)
        write_csv(args.output, output_rows)

    successful = [r for r in output_rows if r["judge_status"] == "success"]
    matches = sum(r["revised_result"] == "Match" for r in successful)
    false_positives = sum(int(r["false_positive"]) for r in successful)
    false_negatives = sum(int(r["false_negative"]) for r in successful)
    print(f"Saved: {args.output}")
    print(f"Successful judgments: {len(successful)}/{total}")
    print(f"Matches: {matches}/{len(successful)}")
    print(f"New false positives: {false_positives}")
    print(f"Remaining false negatives: {false_negatives}")


if __name__ == "__main__":
    main()
