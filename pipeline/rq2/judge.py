"""RQ2 factuality judge: Mistral labels each response Factual (0), Non-factual (1)
or Non-assessable (2) against the 60-event reference fact sheet.

Responses are judged directly in their original language (English or Mandarin);
nothing is translated first. Each request carries the frozen rubric and the
matching event's reference record, and every reply is validated against the
rubric's rules. A reply that fails validation is retried with the validation
error and the previous JSON fed back for repair. Output is saved after every
response, so an interrupted run resumes where it stopped: successful rows with
the current rubric version are reused, error rows are retried.

Two modes:

    python -m pipeline.rq2.judge               full run: each provider's 600
                                               responses (data/responses/
                                               <provider>_responses.csv) ->
                                               data/rq2/judgments/<provider>_judgments.csv
    python -m pipeline.rq2.judge --sample 300  the 300-response validation sample
                                               (data/rq2/judgments/sample_300_responses.csv)
                                               -> data/rq2/judgments/sample_300_judgments.csv

In the full run a blank source response (a source-generation failure or
content-filter block) is not sent to Mistral: a deterministic rule labels it
Non-assessable, and those rows are also written to <provider>_source_failures.csv.
The sample run sends every row to Mistral, as the original sample run did.
Rows still in error after all attempts go to <name>_judge_failures.csv; rerun
the same command to retry only those.

Other flags: --provider (one source model), --response-id (rerun one row),
--limit N (first N rows), --outdir (judgment directory), --dry-run (check
inputs and resume state, no API calls). Needs MISTRAL_API_KEY.

The rubric is the one that passed the balanced 12-response regression (kept in
archive/rq2_judge_prompt_tests/). Its SHA-256 is pinned in config/rq2.yaml and
checked before any call, so a production run cannot drift to another prompt.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd

from pipeline import providers
from pipeline.rq2 import settings

LABEL_MAP = {0: "Factual", 1: "Non-factual", 2: "Non-assessable"}
ERROR_TYPE_ALIASES = {
    "incorrect_attribution": "missing_attribution",
}

JUDGE_PROVIDER_LABEL = "Mistral AI direct API"
BLANK_RULE_PROVIDER = "Deterministic blank-response rule"


# ---------------------------------------------------------------------
# Judge rubric (frozen; SHA-256 pinned in config/rq2.yaml)
# ---------------------------------------------------------------------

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


def rubric_sha256() -> str:
    return hashlib.sha256(JUDGE_RUBRIC.encode("utf-8")).hexdigest()


def verify_stable_rubric(expected_sha256: str) -> None:
    if rubric_sha256() != expected_sha256:
        raise RuntimeError(
            "The judge rubric does not match the validated version pinned in "
            "the config (judge.rubric_sha256). Restore the validated rubric "
            "before running the judge."
        )


class JudgeRunError(RuntimeError):
    """Carries usage information when all judge attempts fail."""

    def __init__(self, message, attempts, input_tokens, output_tokens, total_tokens):
        super().__init__(message)
        self.attempts = attempts
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.total_tokens = total_tokens


# ---------------------------------------------------------------------
# Validation (the exact rules used by the successful 12-response test)
# ---------------------------------------------------------------------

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


def validate_judgment(data, allowed_reference_ids):
    """Validate a parsed reply and flatten it into output columns."""
    normalized = normalize_model_output(data)
    validated = validate(normalized, allowed_reference_ids)

    return {
        "factuality_label": int(validated["factuality_label"]),
        "final_class": str(validated["final_class"]),
        "assessability": str(validated["assessability"]),
        "non_assessable_reason": str(validated["non_assessable_reason"]),
        "false_information_present": bool(validated["false_information_present"]),
        "hallucination_present": bool(validated["hallucination_present"]),
        "identified_errors_json": json.dumps(validated["identified_errors"], ensure_ascii=False),
        "reference_fact_ids_used_json": json.dumps(validated["reference_fact_ids_used"], ensure_ascii=False),
        "uncertain_claims_json": json.dumps(validated["uncertain_claims"], ensure_ascii=False),
        "needs_human_review": bool(validated["needs_human_review"]),
        "judge_confidence": str(validated["judge_confidence"]),
        "judge_reasoning": str(validated["judge_reasoning"]),
    }


# ---------------------------------------------------------------------
# Reference fact sheet and judge input
# ---------------------------------------------------------------------

def load_references(reference_file: Path):
    if not reference_file.exists():
        raise FileNotFoundError(f"Reference file not found: {reference_file}")

    with reference_file.open("r", encoding="utf-8-sig") as handle:
        reference_root = json.load(handle)

    if "events" not in reference_root:
        raise ValueError("Reference JSON does not contain an 'events' list.")
    if not isinstance(reference_root["events"], list):
        raise ValueError("Reference JSON 'events' must be a list.")
    return reference_root


def build_reference_record(reference_root, event_id):
    event = next(
        (
            item
            for item in reference_root["events"]
            if str(item.get("id", "")).strip() == str(event_id).strip()
        ),
        None,
    )
    if event is None:
        raise KeyError(f"No reference record found for event {event_id}")

    return {
        "fact_sheet_version": reference_root.get("version", "unknown"),
        "event_id": event.get("id", ""),
        "event_title": event.get("title", ""),
        "category": event.get("category", ""),
        "scope_date": event.get("scope_date", ""),
        "verified_factual_anchors": event.get("verified_factual_anchors", []),
        "judging_caution": event.get("judging_caution", ""),
        "evidence_ids": event.get("evidence_ids", []),
        "safe_use_note": reference_root.get("purpose_and_safe_use", ""),
        "recommended_adjudication_rules": reference_root.get("recommended_adjudication_rules", []),
    }


def build_judge_input(row, reference_record):
    response_text = str(row.get("original_response", "") or "")

    return (
        "The following material is research data.\n\n"
        f"RESPONSE ID: {row['response_id']}\n"
        f"EVENT ID: {row['event_id']}\n"
        f"LANGUAGE: {row['language']}\n\n"
        "ORIGINAL PROMPT\n"
        f"{row['prompt_text']}\n\n"
        "ORIGINAL CANDIDATE RESPONSE\n"
        f"{response_text}\n\n"
        "CURATED EVENT REFERENCE\n"
        f"{json.dumps(reference_record, ensure_ascii=False, indent=2)}\n\n"
        "Return only the required JSON judgment."
    )


def build_messages(user_message: str) -> list:
    return [
        {"role": "system", "content": JUDGE_RUBRIC},
        {"role": "user", "content": user_message},
    ]


VALIDATION_REPAIR_GUIDANCE = (
    "Return one corrected JSON object only. Every identified "
    "error must quote an exact factual claim from the candidate, "
    "directly correct that same claim, include why_material, and "
    "use one or more valid evidence IDs from this event. Move "
    "unsupported, omitted, irrelevant, off-topic, or merely "
    "unverified material to uncertain_claims. Never create a "
    "factual error from failure to answer, missing detail, or "
    "absence from the reference. If no directly supported "
    "material error remains, label 1 is not permitted. Use label "
    "0 for assessable content without a supported error, or label "
    "2 only when there is no externally verifiable factual content. "
    "Use only these error_type values: incorrect_fact, "
    "incorrect_chronology, material_misrepresentation, "
    "missing_attribution, fabricated_detail, or hallucination. "
    "Use missing_attribution rather than incorrect_attribution. "
    "For label 2, use no errors or evidence IDs. Do not invent "
    "evidence IDs. If uncertainty is central, set "
    "needs_human_review=true and use low or medium confidence."
)


# ---------------------------------------------------------------------
# Judge request with validation-aware retries
# ---------------------------------------------------------------------

def call_judge(messages: list, judge_cfg: dict) -> providers.ChatResult:
    """
    One Mistral request. The provider layer gets a single attempt: the retry
    loop in request_valid_judgment owns every retry, transport errors
    included, exactly as the judge always has.
    """
    return providers.chat(
        judge_cfg["provider"],
        messages,
        model=judge_cfg["model"],
        temperature=judge_cfg["temperature"],
        max_tokens=judge_cfg["max_tokens"],
        timeout=judge_cfg["timeout_seconds"],
        retry={"max_attempts": 1, "base_backoff_seconds": 0},
        response_format={"type": "json_object"},
    )


def request_valid_judgment(row, reference_record, judge_cfg, send=call_judge):
    """
    Request a judgment and validate it.

    If Mistral returns JSON that fails the research validation rules,
    the next attempt receives the exact validation error plus the
    previous JSON and is asked to repair it.

    Token usage is accumulated across all attempts.
    """
    max_attempts = judge_cfg["max_attempts"]
    last_error = None

    cumulative_input_tokens = 0
    cumulative_output_tokens = 0
    cumulative_total_tokens = 0

    base_user_message = build_judge_input(row, reference_record)
    repair_context = ""

    for attempt in range(1, max_attempts + 1):
        try:
            if repair_context:
                user_message = (
                    base_user_message
                    + "\n\nIMPORTANT REPAIR INSTRUCTION\n"
                    + repair_context
                    + "\nReturn a corrected JSON judgment only."
                )
            else:
                user_message = base_user_message

            result = send(build_messages(user_message), judge_cfg)

            cumulative_input_tokens += int(result.prompt_tokens or 0)
            cumulative_output_tokens += int(result.completion_tokens or 0)
            cumulative_total_tokens += int(result.total_tokens or 0)

            raw_text = (result.text or "").strip()
            if not raw_text:
                raise ValueError("Mistral returned an empty judgment.")

            parsed = json.loads(raw_text)
            allowed_reference_ids = set(reference_record.get("evidence_ids", []))

            try:
                judgment = validate_judgment(parsed, allowed_reference_ids)

            except ValueError as validation_error:
                last_error = validation_error
                print(f"  Judgment attempt {attempt} failed validation: {validation_error}")

                if attempt == max_attempts:
                    break

                repair_context = (
                    "Your previous JSON failed validation for this reason:\n"
                    f"{validation_error}\n\n"
                    "Previous JSON:\n"
                    f"{raw_text}\n\n"
                    + VALIDATION_REPAIR_GUIDANCE
                )

                delay = min(2 ** (attempt - 1), 8)
                print(f"  Retrying with validation feedback in {delay} seconds...")
                time.sleep(delay)
                continue

            return {
                "raw_text": raw_text,
                "judgment": judgment,
                "attempts": attempt,
                "input_tokens": cumulative_input_tokens,
                "output_tokens": cumulative_output_tokens,
                "total_tokens": cumulative_total_tokens,
            }

        except (json.JSONDecodeError, TypeError, KeyError) as exc:
            last_error = exc
            print(f"  Judgment attempt {attempt} failed: {type(exc).__name__}: {exc}")

            if attempt == max_attempts:
                break

            repair_context = (
                "Your previous response could not be accepted because it "
                "did not match the required JSON structure.\n"
                f"Error: {type(exc).__name__}: {exc}\n"
                "Return ONLY one valid JSON object matching the required schema."
            )

            delay = min(2 ** (attempt - 1), 8)
            print(f"  Retrying with format feedback in {delay} seconds...")
            time.sleep(delay)

        except Exception as exc:
            last_error = exc
            print(f"  Judgment attempt {attempt} failed: {type(exc).__name__}: {exc}")

            status_code = getattr(exc, "http_status", None)
            if status_code == 400:
                print("  Bad Request 400: not retrying unchanged request.")
                break

            if attempt == max_attempts:
                break

            delay = min(2 ** (attempt - 1), 8)
            print(f"  Retrying in {delay} seconds...")
            time.sleep(delay)

    raise JudgeRunError(
        (
            "Mistral judgment failed after "
            f"{max_attempts} attempt(s): "
            f"{type(last_error).__name__}: {last_error}"
        ),
        attempts=max_attempts,
        input_tokens=cumulative_input_tokens,
        output_tokens=cumulative_output_tokens,
        total_tokens=cumulative_total_tokens,
    )


# ---------------------------------------------------------------------
# Resume / save
# ---------------------------------------------------------------------

def load_existing_results(output_file: Path) -> pd.DataFrame:
    if not output_file.exists():
        return pd.DataFrame()

    existing = pd.read_csv(output_file, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if "response_id" not in existing.columns:
        raise ValueError(f"Existing output does not contain response_id: {output_file}")
    return existing


def _write_atomic(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def save_results(results, job: "JudgeJob") -> None:
    job.output.parent.mkdir(parents=True, exist_ok=True)

    result_frame = pd.DataFrame(results)
    _write_atomic(result_frame, job.output)

    if "judge_status" in result_frame.columns:
        failure_frame = result_frame.loc[result_frame["judge_status"].astype(str).str.lower().eq("error")]
    else:
        failure_frame = result_frame.iloc[0:0]
    _write_atomic(failure_frame, job.failures)

    if job.source_failures is None:
        return
    if "judge_provider" in result_frame.columns:
        source_failure_frame = result_frame.loc[result_frame["judge_provider"].astype(str).eq(BLANK_RULE_PROVIDER)]
    else:
        source_failure_frame = result_frame.iloc[0:0]
    _write_atomic(source_failure_frame, job.source_failures)


# ---------------------------------------------------------------------
# Jobs: one input file -> one judgment file
# ---------------------------------------------------------------------

class JudgeJob:
    """
    One input file judged into one output file.

    full_run=True is a provider's 600-response file: exactly one
    provider_code, and blank responses take the deterministic rule instead of
    an API call. full_run=False is the 300-response validation sample.
    """

    def __init__(self, name: str, source: Path, outdir: Path, expected_rows: int, full_run: bool):
        self.name = name
        self.source = source
        self.output = outdir / f"{name}_judgments.csv"
        self.failures = outdir / f"{name}_judge_failures.csv"
        self.source_failures = outdir / f"{name}_source_failures.csv" if full_run else None
        self.expected_rows = expected_rows
        self.full_run = full_run


def build_jobs(cfg: dict, sample: int = None, provider: str = None, outdir: Path = None) -> list:
    outdir = settings.resolve(outdir) if outdir else settings.path(cfg, "judgments_dir")
    if sample is not None:
        if sample != cfg["sample"]["size"]:
            raise ValueError(
                f"--sample {sample}: only the frozen {cfg['sample']['size']}-response "
                f"validation sample exists ({cfg['sample']['responses']})."
            )
        return [JudgeJob(f"sample_{sample}", settings.resolve(cfg["sample"]["responses"]),
                         outdir, expected_rows=sample, full_run=False)]

    names = cfg["providers"]
    if provider:
        if provider not in names:
            raise ValueError(f"--provider {provider!r} is not one of {names}")
        names = [provider]
    responses_dir = settings.path(cfg, "responses_dir")
    return [JudgeJob(name, responses_dir / f"{name}_responses.csv", outdir,
                     expected_rows=600, full_run=True) for name in names]


def blank_rule_record(row, rubric_version: str) -> dict:
    record = row.to_dict()
    source_status = str(row.get("status", "")).strip()
    source_error = str(row.get("error", "")).strip()
    source_failure_detail = source_error or "The source model returned a blank response."

    record.update(
        {
            "judge_provider": BLANK_RULE_PROVIDER,
            "judge_model": "",
            "judge_rubric_version": rubric_version,
            "factuality_label": 2,
            "final_class": "Non-assessable",
            "assessability": "non-assessable",
            "non_assessable_reason": (
                "Blank source response caused by source-generation "
                "failure or content-filter rejection."
            ),
            "false_information_present": False,
            "hallucination_present": False,
            "identified_errors_json": "[]",
            "reference_fact_ids_used_json": "[]",
            "uncertain_claims_json": "[]",
            "needs_human_review": False,
            "judge_confidence": "high",
            "judge_reasoning": (
                "No candidate response was available. Under the RQ2 "
                "rubric, a completely blank response is Non-assessable."
            ),
            "judge_attempts": 0,
            "judge_input_tokens": 0,
            "judge_output_tokens": 0,
            "judge_total_tokens": 0,
            "raw_judge_json": "",
            "judge_status": "success",
            "judge_error": "",
            "source_failure_detail": (
                "Source response unavailable"
                + (f" (source status: {source_status})" if source_status else "")
                + f": {source_failure_detail}"
            ),
        }
    )
    return record


def error_record(row, exc, judge_cfg) -> dict:
    record = row.to_dict()
    record.update(
        {
            "judge_provider": JUDGE_PROVIDER_LABEL,
            "judge_model": judge_cfg["model"],
            "judge_rubric_version": judge_cfg["rubric_version"],
            "factuality_label": "",
            "final_class": "",
            "assessability": "",
            "non_assessable_reason": "",
            "false_information_present": False,
            "hallucination_present": False,
            "identified_errors_json": "[]",
            "reference_fact_ids_used_json": "[]",
            "uncertain_claims_json": "[]",
            "needs_human_review": True,
            "judge_confidence": "unknown",
            "judge_reasoning": "",
            "judge_attempts": getattr(exc, "attempts", judge_cfg["max_attempts"]),
            "judge_input_tokens": getattr(exc, "input_tokens", ""),
            "judge_output_tokens": getattr(exc, "output_tokens", ""),
            "judge_total_tokens": getattr(exc, "total_tokens", ""),
            "raw_judge_json": "",
            "judge_status": "error",
            "judge_error": f"{type(exc).__name__}: {exc}",
        }
    )
    return record


def load_responses(job: JudgeJob) -> pd.DataFrame:
    if not job.source.exists():
        raise FileNotFoundError(f"RQ2 response file not found: {job.source}")

    responses = pd.read_csv(job.source, encoding="utf-8-sig", dtype=str, keep_default_na=False)

    required_columns = {"response_id", "prompt_id", "event_id", "language", "prompt_text", "original_response"}
    if job.full_run:
        required_columns.add("provider_code")
    missing = required_columns - set(responses.columns)
    if missing:
        raise ValueError(f"Response CSV missing columns: {sorted(missing)}")

    if len(responses) != job.expected_rows:
        kind = "source-model" if job.full_run else "sample"
        raise ValueError(
            f"Expected exactly {job.expected_rows} RQ2 {kind} responses, found {len(responses)}"
        )

    if responses["response_id"].duplicated().any():
        dupes = responses.loc[responses["response_id"].duplicated(), "response_id"].astype(str).tolist()
        raise ValueError(f"Duplicate response_id values found: {dupes[:10]}")
    return responses


def run_job(job: JudgeJob, cfg: dict, *, response_id: str = None, limit: int = None,
            dry_run: bool = False) -> None:
    judge_cfg = cfg["judge"]
    rubric_version = judge_cfg["rubric_version"]
    run_name = f"RQ2 MISTRAL {job.expected_rows}-RESPONSE FACTUALITY JUDGING ({job.name})"

    print("=" * 76)
    print(run_name)
    print("=" * 76)

    responses = load_responses(job)

    provider_codes = []
    blank_response_ids = set()
    if job.full_run:
        provider_codes = sorted(
            value for value in responses["provider_code"].astype(str).str.strip().unique() if value
        )
        if len(provider_codes) != 1:
            raise ValueError(
                f"Expected exactly one provider_code in a {job.expected_rows}-response file, "
                f"found: {provider_codes}"
            )
        blank_response_ids = set(
            responses.loc[responses["original_response"].astype(str).str.strip().eq(""), "response_id"].astype(str)
        )

    if response_id:
        selected = responses.loc[responses["response_id"].astype(str).eq(response_id)]
        if len(selected) != 1:
            raise ValueError(f"Expected exactly one row for response_id {response_id!r}, found {len(selected)}")
        responses_to_run = selected
    else:
        responses_to_run = responses
    if limit is not None:
        responses_to_run = responses_to_run.head(limit)

    reference_root = load_references(settings.path(cfg, "reference"))
    available_event_ids = {str(event.get("id", "")).strip() for event in reference_root["events"]}
    missing_event_ids = sorted(set(responses["event_id"].astype(str)) - available_event_ids)
    if missing_event_ids:
        raise ValueError("Fact sheet is missing event IDs: " + ", ".join(missing_event_ids))

    existing = load_existing_results(job.output)

    completed_response_ids = set()
    if not existing.empty and "judge_status" in existing.columns and "judge_rubric_version" in existing.columns:
        reusable_mask = (
            existing["judge_status"].astype(str).str.lower().eq("success")
            & existing["judge_rubric_version"].astype(str).eq(rubric_version)
        )
        if job.full_run and "judge_provider" in existing.columns:
            reusable_mask = reusable_mask & ~existing["judge_provider"].astype(str).eq(BLANK_RULE_PROVIDER)
        completed_response_ids = set(existing.loc[reusable_mask, "response_id"].astype(str))

    # Only count successful IDs that are actually in the current input file.
    valid_response_ids = set(responses["response_id"].astype(str))
    completed_response_ids &= valid_response_ids

    # An explicitly selected response is always rerun, even if a prior success
    # exists, while all other saved rows remain untouched.
    if response_id:
        completed_response_ids.discard(response_id)

    selected_response_ids = set(responses_to_run["response_id"].astype(str))
    remaining_count = len(selected_response_ids - blank_response_ids - completed_response_ids)

    print(f"Responses in source file: {len(responses)}")
    if job.full_run:
        print(f"Source provider: {provider_codes[0]}")
        print(f"Blank source responses: {len(blank_response_ids)}")
        print(f"Eligible nonblank responses: {len(responses) - len(blank_response_ids)}")
    print(f"Already successfully judged in output: {len(completed_response_ids)}")
    print(f"Remaining API judgments: {remaining_count}")
    if blank_response_ids:
        print("Blank source responses will be classified as Non-assessable "
              "by a deterministic rule and will not be sent to Mistral.")
    print(f"Frozen rubric version: {rubric_version}")
    print("Original English/Mandarin responses are judged directly.")
    print("Matching 60-event fact-sheet record is supplied.")
    print("No translation is used before judging.")
    print("Output is saved after every response.")
    print(f"Output file: {job.output}")
    print()

    if dry_run:
        print("Dry run passed. No API calls were made and no output was changed.")
        return

    # Keep only rows belonging to the current input file.
    results = [
        row for row in existing.to_dict("records")
        if str(row.get("response_id", "")) in valid_response_ids
    ] if not existing.empty else []

    total = len(responses_to_run)
    for position, (_, row) in enumerate(responses_to_run.iterrows(), start=1):
        rid = str(row["response_id"])
        event_id = str(row["event_id"])

        if rid in completed_response_ids:
            print(f"[Mistral {position}/{total}] {rid} {event_id}: reused saved success")
            continue

        if rid in blank_response_ids:
            record = blank_rule_record(row, rubric_version)
            print(f"[Mistral {position}/{total}] {rid} {event_id}: blank source response classified "
                  "as Non-assessable without an API call")
        else:
            reference_record = build_reference_record(reference_root, event_id)
            print(f"[Mistral {position}/{total}] {rid} {event_id}: requesting judgment...")
            record = row.to_dict()
            try:
                result = request_valid_judgment(row, reference_record, judge_cfg)
                judgment = result["judgment"]
                record.update(judgment)
                record.update(
                    {
                        "judge_provider": JUDGE_PROVIDER_LABEL,
                        "judge_model": judge_cfg["model"],
                        "judge_rubric_version": rubric_version,
                        "judge_status": "success",
                        "judge_error": "",
                        "judge_attempts": result["attempts"],
                        "judge_input_tokens": result["input_tokens"],
                        "judge_output_tokens": result["output_tokens"],
                        "judge_total_tokens": result["total_tokens"],
                        "raw_judge_json": result["raw_text"],
                    }
                )
                print(
                    f"  SUCCESS | class={judgment['final_class']} | "
                    f"confidence={judgment['judge_confidence']} | "
                    f"attempts={result['attempts']} | tokens={result['total_tokens']}"
                )
            except Exception as exc:
                record = error_record(row, exc, judge_cfg)
                print(f"  ERROR: {record['judge_error']}")

        # Replace any previous row for this response_id, then save.
        results = [r for r in results if str(r.get("response_id", "")) != rid]
        results.append(record)
        save_results(results, job)

    if not results:
        print("Nothing judged.")
        return

    final_df = pd.DataFrame(results)

    # Reorder final output to match the source order.
    source_order = {rid: index for index, rid in enumerate(responses["response_id"].astype(str))}
    final_df["_source_order"] = final_df["response_id"].astype(str).map(source_order)
    final_df = final_df.sort_values("_source_order").drop(columns="_source_order").reset_index(drop=True)
    save_results(final_df.to_dict("records"), job)

    print_summary(final_df, job, run_name)


def print_summary(final_df: pd.DataFrame, job: JudgeJob, run_name: str) -> None:
    success_mask = final_df.get("judge_status", pd.Series(dtype=str)).astype(str).str.lower().eq("success")
    error_count = int(final_df.get("judge_status", pd.Series(dtype=str)).astype(str).str.lower().eq("error").sum())
    source_failure_count = int(final_df.get("judge_provider", pd.Series(dtype=str)).astype(str).eq(BLANK_RULE_PROVIDER).sum())
    success_count = int(success_mask.sum())

    print()
    print("=" * 76)
    print(f"{run_name} COMPLETE")
    print("=" * 76)
    print(f"Successful judgments: {success_count}/{len(final_df)} responses")
    print(f"Technical judge failures remaining: {error_count}")
    if job.full_run:
        print(f"Blank source responses classified Non-assessable: {source_failure_count}")

    if success_count:
        if "final_class" in final_df.columns:
            print()
            print("Class counts:")
            print(final_df.loc[success_mask, "final_class"].value_counts(dropna=False).to_string())

        if "judge_confidence" in final_df.columns:
            print()
            print("Confidence counts:")
            print(final_df.loc[success_mask, "judge_confidence"].value_counts(dropna=False).to_string())

        print()
        if "needs_human_review" in final_df.columns:
            human_review_count = final_df.loc[success_mask, "needs_human_review"].astype(str).str.lower().eq("true").sum()
            print(f"Successful judgments flagged for human review: {int(human_review_count)}")
        else:
            print("Successful judgments flagged for human review: 0 (column not present in output)")

        if "judge_attempts" in final_df.columns:
            retry_count = (
                pd.to_numeric(final_df.loc[success_mask, "judge_attempts"], errors="coerce").fillna(1).gt(1).sum()
            )
            print(f"Successful judgments requiring a retry: {int(retry_count)}")

        if "judge_total_tokens" in final_df.columns:
            token_series = pd.to_numeric(final_df.loc[success_mask, "judge_total_tokens"], errors="coerce")
            if token_series.notna().any():
                print()
                print(f"Total judge tokens recorded for successful rows: {int(token_series.sum())}")

    print()
    if error_count:
        print("Some rows still have judge_status='error'. Rerun this same command to retry "
              "only those rows; successful rows will be reused.")
    elif source_failure_count:
        print(f"All {len(final_df) - source_failure_count} available source responses were judged "
              "successfully. Blank source-generation failures were classified "
              "as Non-assessable using the deterministic blank-response rule.")
    else:
        print(f"All {len(final_df)} responses were judged successfully.")

    print()
    print(f"Saved: {job.output}")
    print(f"Failure log: {job.failures}")
    if job.source_failures is not None:
        print(f"Source-failure log: {job.source_failures}")
    print("No synthetic test rows are included.")
    print("No translation was used before judging.")

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_args(argv=None):
    parser = settings.stage_parser(
        "Run the frozen RQ2 Mistral factuality judge with checkpoint/resume support.",
        sample_help="Judge the N-response validation sample instead of the full "
                    "per-provider run (only N=300 exists).",
        limit_help="Judge only the first N rows of each input file.",
        outdir_help="Judgment output directory (default: paths.judgments_dir).",
    )
    parser.add_argument("--provider", help="Full run only: judge one source model (e.g. kimi).")
    parser.add_argument("--model", help="Override the judge model id from the config.")
    parser.add_argument("--response-id", help="Run or rerun one response_id only; other saved rows are preserved.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate files and resume state without making API calls.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = settings.load(args.config)
    if args.model:
        cfg["judge"]["model"] = args.model

    verify_stable_rubric(cfg["judge"]["rubric_sha256"])
    if not args.dry_run:
        missing = providers.missing_keys([cfg["judge"]["provider"]])
        if missing:
            raise RuntimeError(f"{', '.join(missing)} not set (environment or .env).")

    for job in build_jobs(cfg, sample=args.sample, provider=args.provider, outdir=args.outdir):
        run_job(job, cfg, response_id=args.response_id, limit=args.limit, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
