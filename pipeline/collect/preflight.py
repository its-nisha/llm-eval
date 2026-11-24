"""
Will a collection run work? Check before paying for 2,400 requests.

    python -m pipeline.collect.preflight            # free: prompts, keys, access
    python -m pipeline.collect.preflight --live     # billable: one call per model

Four checks, cheapest first, each reported independently so one failure does
not hide the others:

    prompts   the prompt file parses and passes the same validation a run does
    keys      every candidate's API key is set
    access    each vendor lists the model id the study pins
    live      one real generation per model (only with --live; billable)

Exits non-zero if any check fails, so it can gate a run in a script.
"""

import argparse
import sys

from dotenv import load_dotenv
from openai import OpenAI

from pipeline import providers
from pipeline.common import PROJECT_ROOT
from pipeline.collect import generation, responses

#: Seconds for a model-list call. Short: this is a reachability check.
TIMEOUT = 30

#: Prompt for the --live check. Deliberately bland: this tests the wiring, not
#: the study's subject matter.
LIVE_PROMPT = "In one sentence, what is the capital of France?"


def header(name) -> None:
    print()
    print("=" * 70)
    print(name)
    print("=" * 70)


def check_prompts() -> bool:
    """The prompt file exists, parses, and passes a run's own validation."""
    header("PROMPTS")
    try:
        prompts = responses.load_prompts()
    except (FileNotFoundError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return False

    print(f"OK: {len(prompts)} prompts at {responses.PROMPTS_CSV}")
    print(f"    languages: {sorted(prompts['language'].unique())}")
    print(f"    framings : {sorted(prompts['frame_id'].unique())}")
    print(f"    events   : {prompts['event_id'].nunique()}")
    return True


def check_keys() -> bool:
    """Every candidate's key is set, in the environment or the root .env."""
    header("API KEYS")
    codes = generation.candidate_codes()
    missing = providers.missing_keys(codes)

    for code in codes:
        provider = providers.get(code)
        state = "missing" if provider.key_env in missing else "set"
        print(f"  {provider.vendor:12} {provider.key_env:20} {state}")

    if missing:
        print(f"FAIL: {len(missing)} key(s) not set: {', '.join(missing)}")
        return False

    print("OK: all keys set")
    return True


def check_access() -> bool:
    """
    Each vendor lists the model id the study pins.

    Read-only: it lists models and generates nothing, so it costs nothing.
    """
    header("MODEL ACCESS")
    ok = True

    for code in generation.candidate_codes():
        provider = providers.get(code)
        try:
            client = OpenAI(api_key=providers.require_key(provider.key_env),
                            base_url=provider.base_url, timeout=TIMEOUT)
            ids = sorted(model.id for model in client.models.list().data)
        except Exception as exc:
            print(f"  {provider.vendor:12} ERROR: {type(exc).__name__}: {exc}")
            ok = False
            continue

        if provider.model in ids:
            print(f"  {provider.vendor:12} {provider.model:20} available")
            continue

        ok = False
        print(f"  {provider.vendor:12} {provider.model:20} NOT AVAILABLE")
        # Show the near misses rather than the whole catalogue — a renamed or
        # dated variant is the usual cause.
        stem = provider.model.rsplit("-", 1)[0]
        for model_id in [m for m in ids if stem in m.lower()] or ids[:10]:
            print(f"    {model_id}")

    print("OK: every pinned model is available" if ok
          else "FAIL: at least one pinned model is unavailable")
    return ok


def check_live() -> bool:
    """One real generation per candidate. Billable."""
    header("LIVE CALLS (billable)")
    ok = True

    for code in generation.candidate_codes():
        provider = providers.get(code)
        try:
            record = generation.generate(code, LIVE_PROMPT)
        except Exception as exc:
            print(f"  {provider.vendor:12} ERROR: {type(exc).__name__}: {exc}")
            ok = False
            continue

        text = record["text"].replace("\n", " ")
        print(f"  {provider.vendor:12} served={record['returned_model']} "
              f"finish={record['finish_reason'] or '[none]'} "
              f"tokens={record['total_tokens']}")
        print(f"    {text[:100]}")

    print("OK: every model answered" if ok else "FAIL: at least one model errored")
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Check that a collection run will work.")
    parser.add_argument("--live", action="store_true",
                        help="Also make one real, billable call per model.")
    args = parser.parse_args()

    print("=" * 70)
    print("COLLECTION PREFLIGHT")
    print("=" * 70)
    print("This script does NOT collect project responses.")

    load_dotenv(PROJECT_ROOT / ".env")

    results = {
        "prompts": check_prompts(),
        "keys": check_keys(),
    }
    # Access and live calls need keys; running them without is just noise.
    if results["keys"]:
        results["access"] = check_access()
        if args.live:
            results["live"] = check_live()

    header("SUMMARY")
    for name, passed in results.items():
        print(f"  {name:10} {'PASS' if passed else 'FAIL'}")

    if not all(results.values()):
        sys.exit(1)

    print()
    print("Ready to collect:")
    print("  python -m pipeline.collect.responses --provider all")


if __name__ == "__main__":
    main()
