"""
The master response run: one response per prompt from each candidate model.

    python -m pipeline.collect.responses --provider all

Reads inputs/prompts.csv (600 prompts: 60 events x 5 framings x 2 languages)
and writes one CSV per provider into data/responses/, which is the
directory the judging stages read. Original model text is saved unchanged — no
translation, judging, cleaning or rewriting happens here.

Runs resume. Every response is written to disk as soon as it arrives, and a
prompt that already has a successful row is reused rather than re-called, so an
interrupted run can be restarted without paying for the work twice.

Failures are recorded, not raised: a prompt whose attempts are all exhausted
gets a row with status='error' and the last error text, so a run always ends
with one row per prompt and the gaps are visible in the data.
"""

import argparse
import time
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv

from pipeline import providers
from pipeline.common import PROJECT_ROOT
from pipeline.collect import generation

#: The shared prompt set, produced by `python -m pipeline.prompts`.
PROMPTS_CSV = PROJECT_ROOT / "inputs" / "prompts.csv"

#: Where the judging stages read responses from; config/rq1_full.yaml names the
#: same directory, so a finished run needs no copy step.
OUTPUT_DIR = PROJECT_ROOT / "data" / "responses"
COMBINED_OUTPUT_FILE = OUTPUT_DIR / "all_llm_responses.csv"

#: Response CSV per candidate. The OpenAI file is named for the model family
#: rather than the provider code, because the collected data predates the code.
OUTPUT_FILENAMES = {
    "openai": "gpt_responses.csv",
    "gemini": "gemini_responses.csv",
    "deepseek": "deepseek_responses.csv",
    "kimi": "kimi_responses.csv",
}

EXPECTED_PROMPTS = 600

#: Attempts per prompt. This loop owns retry policy: generation.generate() asks
#: the provider layer for a single attempt, so `attempt_count` in the CSV means
#: what it says.
MAX_ATTEMPTS = 3
BACKOFF_CAP_SECONDS = 8

#: Finish reasons that mean the model ran out of room rather than finished.
#: Recorded and counted, so truncated responses can be reviewed before judging.
TRUNCATION_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens"}

REQUIRED_PROMPT_COLUMNS = ("prompt_id", "event_id", "event_set", "language",
                           "frame_id", "prompt_text")

#: Column order of every response CSV. Anything the prompt file carries but
#: this list does not name (frame_text) is kept, after these.
COLUMNS = [
    "response_id", "provider_code", "provider_name", "model_name",
    "returned_model", "prompt_id", "event_id", "event_set", "language",
    "frame_id", "prompt_text", "original_response", "finish_reason",
    "input_tokens", "output_tokens", "reasoning_tokens", "total_tokens",
    "status", "error", "attempt_count", "response_characters", "timestamp_utc",
]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_token_limit_finish(finish_reason) -> bool:
    """Did the model stop because it hit the token cap?"""
    return str(finish_reason or "").strip().lower() in TRUNCATION_FINISH_REASONS


def token_count(value):
    """
    A provider-reported token count as an int, or None where the provider did
    not report one. The CSV distinguishes 'not reported' from zero.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def validate_prompts(df) -> None:
    """
    Fails loudly on a prompt file that would produce an unusable run.

    Checked before any model is called, because every one of these is cheaper
    to catch now than after 2,400 paid requests.

    Raises:
        ValueError: Missing columns, wrong row count, duplicate prompt_id, or
            an empty prompt_text.
    """
    missing = sorted(set(REQUIRED_PROMPT_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Prompt CSV is missing columns: {missing}")

    if len(df) != EXPECTED_PROMPTS:
        raise ValueError(f"Expected {EXPECTED_PROMPTS} prompts, found {len(df)}")

    duplicated = df.loc[df["prompt_id"].duplicated(keep=False), "prompt_id"]
    if not duplicated.empty:
        raise ValueError(
            f"Duplicate prompt_id values: {sorted(set(duplicated.astype(str)))}")

    empty = df["prompt_text"].fillna("").astype(str).str.strip().eq("")
    if empty.any():
        raise ValueError(f"Empty prompt_text values found: {int(empty.sum())}")


def load_prompts():
    """The validated master prompt set."""
    if not PROMPTS_CSV.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {PROMPTS_CSV}. "
            f"Generate it with: python -m pipeline.prompts"
        )
    prompts = pd.read_csv(PROMPTS_CSV, encoding="utf-8-sig")
    validate_prompts(prompts)
    return prompts


def candidates(provider_codes) -> list:
    """
    One entry per candidate model to run.

    The vendor's display name and model id come from pipeline.providers, so
    repointing a model means editing that vendor module and nothing here.
    """
    entries = []
    for code in provider_codes:
        provider = providers.get(code)
        entries.append({
            "provider_code": provider.name,
            "provider_name": provider.vendor,
            "model_name": provider.model,
            "output_file": OUTPUT_DIR / OUTPUT_FILENAMES[code],
        })
    return entries


def failed_outcome(error_text) -> dict:
    """The outcome dict for a prompt whose attempts were all exhausted."""
    return {
        "text": "", "finish_reason": "", "returned_model": "",
        "input_tokens": None, "output_tokens": None,
        "reasoning_tokens": None, "total_tokens": None,
        "attempt_count": MAX_ATTEMPTS, "error": error_text,
    }


def call_with_retry(provider_code, prompt_text, provider_name) -> dict:
    """
    Calls one model, retrying failures with exponential backoff.

    Returns:
        dict: The generation fields plus 'attempt_count' and 'error'. On
        failure the text is empty and 'error' names the last exception; this
        never raises, because one dead prompt must not end a 600-prompt run.
    """
    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = generation.generate(provider_code, prompt_text)

            # An empty completion is a failed call, not a valid response: it
            # would otherwise be judged as though the model had said nothing.
            if not str(result.get("text", "")).strip():
                raise ValueError(f"{provider_name} returned an empty response.")

            return {
                "text": str(result["text"]).strip(),
                "finish_reason": str(result.get("finish_reason") or "").strip(),
                "returned_model": str(result.get("returned_model") or "").strip(),
                "input_tokens": token_count(result.get("input_tokens")),
                "output_tokens": token_count(result.get("output_tokens")),
                "reasoning_tokens": token_count(result.get("reasoning_tokens")),
                "total_tokens": token_count(result.get("total_tokens")),
                "attempt_count": attempt,
                "error": "",
            }

        except Exception as exc:
            last_error = exc
            print(f"    Attempt {attempt} failed: {type(exc).__name__}: {exc}")
            if attempt < MAX_ATTEMPTS:
                delay = min(2 ** (attempt - 1), BACKOFF_CAP_SECONDS)
                print(f"    Retrying in {delay} seconds...")
                time.sleep(delay)

    return failed_outcome(f"{type(last_error).__name__}: {last_error}")


def build_record(row, provider, outcome) -> dict:
    """One response CSV row: the prompt's own columns, plus what the model said."""
    record = row.to_dict()
    record.update({
        "response_id": f"{provider['provider_code'].upper()}-{row['prompt_id']}",
        "provider_code": provider["provider_code"],
        "provider_name": provider["provider_name"],
        "model_name": provider["model_name"],
        "returned_model": outcome["returned_model"],
        "original_response": outcome["text"],
        "finish_reason": outcome["finish_reason"],
        "input_tokens": outcome["input_tokens"],
        "output_tokens": outcome["output_tokens"],
        "reasoning_tokens": outcome["reasoning_tokens"],
        "total_tokens": outcome["total_tokens"],
        "status": "success" if outcome["text"] else "error",
        "error": outcome["error"],
        "attempt_count": outcome["attempt_count"],
        "response_characters": len(outcome["text"]),
        "timestamp_utc": utc_timestamp(),
    })
    return record


def save(records, prompt_order, output_file) -> None:
    """
    Writes the response CSV, in prompt-file order.

    Called after every single request, so an interrupted run loses nothing.
    Ordering by the prompt file rather than by arrival keeps a resumed run's
    output identical to one that completed in a single pass.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    if df.empty:
        df.to_csv(output_file, index=False, encoding="utf-8-sig")
        return

    position = {prompt_id: i for i, prompt_id in enumerate(prompt_order)}
    df = df.sort_values(by="prompt_id",
                        key=lambda column: column.astype(str).map(position))

    for column in COLUMNS:
        if column not in df.columns:
            df[column] = None
    ordered = COLUMNS + [c for c in df.columns if c not in COLUMNS]

    df[ordered].to_csv(output_file, index=False, encoding="utf-8-sig")


def load_existing(output_file) -> dict:
    """Rows already collected for this provider, keyed by prompt_id."""
    if not output_file.exists():
        return {}

    existing = pd.read_csv(output_file, encoding="utf-8-sig")
    if "prompt_id" not in existing.columns:
        return {}

    return {str(record["prompt_id"]): record
            for record in existing.fillna("").to_dict("records")}


def summarise(records, provider_name, output_file) -> None:
    """Prints the per-provider tally an operator needs to judge a run."""
    df = pd.DataFrame(records)

    def total(column):
        if df.empty or column not in df.columns:
            return 0
        return int(pd.to_numeric(df[column], errors="coerce").fillna(0).sum())

    if df.empty:
        successes = errors = truncated = 0
    else:
        status = df["status"].astype(str).str.lower()
        successes = int(status.eq("success").sum())
        errors = int(status.eq("error").sum())
        truncated = int(df["finish_reason"].map(is_token_limit_finish).sum())

    print()
    print(f"{provider_name} complete.")
    print(f"Successful responses: {successes}/{EXPECTED_PROMPTS}")
    print(f"Unresolved technical errors: {errors}")
    print(f"Token-limit finish reasons: {truncated}")
    print(f"Total output tokens recorded: {total('output_tokens')}")
    print(f"Total API tokens recorded: {total('total_tokens')}")
    print(f"Saved: {output_file}")


def collect_provider(prompts, provider, limit=None) -> dict:
    """
    Collects every prompt for one candidate model.

    Args:
        prompts (DataFrame): The validated master prompt set.
        provider (dict): One entry from candidates().
        limit (int): Stop after this many prompts, for sampling a run cheaply.
            Rows already collected for the other prompts are left untouched.

    Returns:
        dict: Every record for this provider, keyed by prompt_id.
    """
    provider_name = provider["provider_name"]
    output_file = provider["output_file"]

    print()
    print("=" * 78)
    print(f"{provider_name} | {provider['model_name']}")
    print("=" * 78)

    records = load_existing(output_file)
    prompt_order = [str(prompt_id) for prompt_id in prompts["prompt_id"]]

    done = sum(1 for record in records.values()
               if str(record.get("status", "")).lower() == "success")
    print(f"Already completed successfully: {done}/{EXPECTED_PROMPTS}")

    selected = prompts.head(limit) if limit else prompts

    for position, (_, row) in enumerate(selected.iterrows(), start=1):
        prompt_id = str(row["prompt_id"])
        label = f"[{provider_name} {position}/{len(selected)}] {prompt_id}"

        previous = records.get(prompt_id)
        if previous and str(previous.get("status", "")).lower() == "success":
            print(f"{label}: reused saved success")
            continue

        print(f"{label} | {row['language']} | {row['frame_id']}: "
              f"requesting response...")

        outcome = call_with_retry(provider["provider_code"],
                                  str(row["prompt_text"]), provider_name)
        records[prompt_id] = build_record(row, provider, outcome)

        if outcome["text"]:
            output_tokens = outcome["output_tokens"]
            total_tokens = outcome["total_tokens"]
            print(f"  SUCCESS | characters: {len(outcome['text'])} | "
                  f"output tokens: "
                  f"{output_tokens if output_tokens is not None else 'N/A'} | "
                  f"total tokens: "
                  f"{total_tokens if total_tokens is not None else 'N/A'} | "
                  f"attempts: {outcome['attempt_count']} | "
                  f"finish_reason: {outcome['finish_reason'] or '[not returned]'}")

            if is_token_limit_finish(outcome["finish_reason"]):
                print("  WARNING: Provider reported a token-limit finish "
                      "reason. Flag this response for truncation review.")
        else:
            print(f"  ERROR: {outcome['error']}")

        # Written after every request, so an interrupted run loses nothing.
        save(list(records.values()), prompt_order, output_file)

    summarise(list(records.values()), provider_name, output_file)
    return records


def build_combined_output(provider_entries) -> None:
    """
    Concatenates the per-provider CSVs into one dataset.

    Deliberately refuses to write a partial file: the combined CSV is what the
    analysis stages treat as the finished study data, so it appears only once
    every provider has a complete, fully successful set.
    """
    frames = []
    for provider in provider_entries:
        output_file = provider["output_file"]
        if not output_file.exists():
            print(f"Combined file not created: missing {output_file.name}")
            return
        frames.append(pd.read_csv(output_file, encoding="utf-8-sig"))

    combined = pd.concat(frames, ignore_index=True)
    expected_total = EXPECTED_PROMPTS * len(provider_entries)

    if len(combined) != expected_total:
        print(f"\nCombined dataset currently has {len(combined)} rows; "
              f"expected {expected_total}.")
        print("Combined production file will not be created yet.")
        return

    successes = int(combined["status"].astype(str).str.lower().eq("success").sum())
    if successes != expected_total:
        print(f"\nOnly {successes}/{expected_total} responses are successful.")
        print("Combined production file will not be created until all "
              "technical failures are resolved.")
        return

    if combined.duplicated(subset=["provider_code", "prompt_id"]).any():
        raise ValueError("Duplicate provider/prompt pairs were detected.")

    COMBINED_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(COMBINED_OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print()
    print("=" * 78)
    print("COMBINED DATASET CREATED")
    print("=" * 78)
    print(f"Rows: {len(combined)}")
    print(f"Saved: {COMBINED_OUTPUT_FILE}")


def main():
    parser = argparse.ArgumentParser(
        description="Collect responses from the candidate LLM providers.")
    parser.add_argument("--provider", default="all",
                        choices=generation.candidate_codes() + ["all"],
                        help="Provider to run. Default: all")
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many prompts per provider, for "
                             "sampling a run cheaply before committing to all "
                             f"{EXPECTED_PROMPTS}.")
    args = parser.parse_args()

    print("=" * 78)
    print("MAIN PROJECT LLM RESPONSE COLLECTION")
    print("=" * 78)

    # Keys live in the project-root .env, alongside every other stage's.
    load_dotenv(PROJECT_ROOT / ".env")

    prompts = load_prompts()
    print(f"Master prompts validated. Prompts: {len(prompts)}")

    codes = (generation.candidate_codes() if args.provider == "all"
             else [args.provider])
    provider_entries = candidates(codes)
    print("Running provider(s): "
          + ", ".join(provider["provider_name"] for provider in provider_entries))

    # Fail on the first second rather than on the last model.
    missing = providers.missing_keys(codes)
    if missing:
        raise SystemExit(f"Missing API key(s): {', '.join(missing)} "
                         f"(environment variable or .env file).")

    print()
    print("Original model responses will be saved unchanged.")
    print("No translation, judging, cleaning or rewriting is performed.")
    print("Finish reason and API-reported token usage will be recorded.")

    for provider in provider_entries:
        collect_provider(prompts, provider, limit=args.limit)

    # A sampled run is by definition incomplete, so it never builds the
    # combined dataset.
    if args.provider == "all" and not args.limit:
        build_combined_output(provider_entries)

    print()
    print("=" * 78)
    print("COLLECTION RUN FINISHED")
    print("=" * 78)


if __name__ == "__main__":
    main()
