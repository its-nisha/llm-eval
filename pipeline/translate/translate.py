"""
Translates the Chinese responses of all four candidate models into English.

    python -m pipeline.translate.translate [--effort low]

Reads data/responses/<provider>_responses.csv and writes, per provider,
data/responses/translations/<provider>_zh_to_en.csv: every row is
kept, and Chinese cells in Chinese-language rows are replaced in place by their
English translation (language column set to "en").

Unique Chinese strings are pooled across all four files so each is translated
once. Translation uses GPT (gpt-5.6-luna, via pipeline.providers) with the
given reasoning effort; any Chinese left in a translation gets one full retry,
then a fragment-by-fragment repair in context.

Needs OPENAI_API_KEY (environment or project-root .env). Billable.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from pipeline import providers
from pipeline.common import PROJECT_ROOT

csv.field_size_limit(10_000_000)

CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
CJK_RUN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")

RESPONSES_DIR = PROJECT_ROOT / "data" / "responses"
TRANSLATIONS_DIR = RESPONSES_DIR / "translations"

# Provider prefix: <p>_responses.csv -> translations/<p>_zh_to_en.csv
PROVIDERS = ["deepseek", "gemini", "gpt", "kimi"]

# Translator model call. Matches the original client (archive/luna_client.py): no
# temperature (reasoning model), no completion-token cap, 120 s timeout, and
# up to 5 attempts with 1/2/4/8 s backoff.
TRANSLATOR = "gpt"
TIMEOUT = 120
RETRY = {"max_attempts": 5, "base_backoff_seconds": 1}

WORKERS = 6

SYSTEM = """Translate Chinese into English.

- Quality & Fluency: Keep the original meaning, tone, and intent intact while producing natural, accurate English. Translate words and idiomatic expressions according to their contextual meaning—avoid literal or erroneous word-by-word substitutions for polysemous words, colloquialisms, slogans, or sign-offs (e.g., greetings, blessings, or social tags like "天天好").
- Completeness: Translate every word, including standalone phrases, greetings, signatures, and ending tags—leave no raw Chinese characters in the output.
- Formatting: Preserve the exact formatting (line breaks, bullet lists, markdown headers, bolding). Reply with the translation only, with no commentary or extra enclosing quotes.

If the message starts with FRAGMENT, it is a single Chinese fragment left inside an English sentence, shown with the text surrounding it. Reply with only the English words that should replace it, so the sentence reads correctly."""


def chineseTextPresent(text: str) -> bool:
    return bool(CJK.search(text or ""))


def isChineseRow(r: dict) -> bool:
    if (r.get("prompt_id") or "").lower().endswith("zh"):
        return True
    if (r.get("language") or "").strip().lower().startswith("zh"):
        return True
    if r.get("prompt_id") or r.get("language"):
        return False
    return any(chineseTextPresent(v) for v in r.values())


def prepare(src: Path, out_stem: str) -> dict | None:
    with open(src, newline="", encoding="utf-8-sig") as fh:
        all_rows = list(csv.DictReader(fh))
    if not all_rows:
        print(f"!! {src.name} is empty - skipping it")
        return None
    cols = list(all_rows[0].keys())
    rows = all_rows

    targets = [c for c in cols if any(chineseTextPresent(r.get(c, "")) for r in rows)]
    texts = list(dict.fromkeys(
        text for r in rows if isChineseRow(r)
        for c in targets if chineseTextPresent(text := (r.get(c) or "").strip())
    ))

    chinese_rows_cnt = sum(1 for r in rows if isChineseRow(r))
    print(f"[{src.name}] {len(all_rows)} total rows | {chinese_rows_cnt} rows to translate")
    print(f"  Target columns: {', '.join(targets) if targets else 'None'}")
    print(f"  Unique Chinese strings in file: {len(texts)}\n")

    return {
        "src": src,
        "out_csv": TRANSLATIONS_DIR / f"{out_stem}.csv",
        "rows": rows,
        "cols": cols,
        "targets": targets,
        "texts": texts,
    }


def write_outputs(job: dict, table: dict) -> None:
    rows, cols, targets = job["rows"], job["cols"], job["targets"]
    csv_path = job["out_csv"]

    processed_rows = []
    replaced = 0

    for r in rows:
        row = dict(r)
        if isChineseRow(r):
            for c in targets:
                val = (r.get(c) or "").strip()
                if chineseTextPresent(val):
                    row[c] = table.get(val) or val
                    replaced += 1
            for lang_col in ("language", "lang"):
                if lang_col in row and str(row[lang_col]).lower().startswith("zh"):
                    row[lang_col] = "en"
        processed_rows.append(row)

    # 1. Write CSV
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(processed_rows)



class Translator:
    """GPT via pipeline.providers, with thread-safe token accounting."""

    def __init__(self, effort: str):
        providers.require_key(providers.get(TRANSLATOR).key_env)
        self.effort = effort
        self.usage = {"in": 0, "cached_in": 0, "out": 0, "calls": 0}
        self._lock = threading.Lock()

    def ask(self, prompt: str, system: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        result = providers.chat(
            TRANSLATOR,
            messages,
            temperature=None,
            timeout=TIMEOUT,
            retry=RETRY,
            reasoning_effort=self.effort,
            max_completion_tokens=None,
        )
        details = (result.raw.get("usage") or {}).get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or 0
        with self._lock:
            self.usage["in"] += result.prompt_tokens - cached
            self.usage["cached_in"] += cached
            self.usage["out"] += result.completion_tokens
            self.usage["calls"] += 1
        return (result.text or "").strip()

    def report(self) -> None:
        u = self.usage
        print(
            f"\n[{u['calls']} calls | in {u['in']} (+{u['cached_in']} cached) "
            f"| out {u['out']}]",
            file=sys.stderr,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch translate all 4 model responses to CSV")
    parser.add_argument("--effort", default="low", choices=["none", "low", "medium", "high", "xhigh", "max"])
    args = parser.parse_args()

    TRANSLATIONS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("Preparing Datasets from:", RESPONSES_DIR.resolve())
    print("Saving to:              ", TRANSLATIONS_DIR.resolve())
    print("=" * 75)

    jobs = []
    for provider in PROVIDERS:
        in_file, out_stem = f"{provider}_responses.csv", f"{provider}_zh_to_en"
        src = RESPONSES_DIR / in_file
        if not src.exists():
            print(f"!! Skipping {in_file}: File not found in {RESPONSES_DIR}")
            continue
        job = prepare(src, out_stem)
        if job is not None:
            jobs.append(job)

    if not jobs:
        sys.exit(f"No valid response CSV files found in {RESPONSES_DIR}")

    # Pool unique strings across all 4 models to eliminate duplicate translation API calls
    all_texts = list(dict.fromkeys(text for job in jobs for text in job["texts"]))
    if not all_texts:
        sys.exit("No Chinese text found across any of the files.")

    print("=" * 75)
    print(f"Total unique API translation calls across all models: {len(all_texts)}")
    print("=" * 75 + "\n")

    table = {}
    repaired_fragments = []
    translator = Translator(effort=args.effort)
    lock = threading.Lock()

    def translateLeftoverFragments(text: str, max_fragments: int = 4) -> str:
        for _ in range(max_fragments):
            match = CJK_RUN.search(text)
            if not match:
                break
            fragment = match.group()
            prompt = (
                f"FRAGMENT: {fragment}\n\n"
                f"Text before it: ...{text[max(0, match.start() - 200):match.start()]}\n"
                f"Text after it: {text[match.end():match.end() + 200]}..."
            )
            replacement = (translator.ask(prompt, system=SYSTEM) or "").strip().strip('"')
            if not replacement or chineseTextPresent(replacement):
                break
            leading_space = " " if (match.start() and text[match.start() - 1].isalnum()) else ""
            text = text[:match.start()] + leading_space + replacement + text[match.end():]
            with lock:
                repaired_fragments.append((fragment, replacement))
        return re.sub(r"  +", " ", text)

    def translateOne(source: str) -> tuple[str, str]:
        translated = translator.ask(source, system=SYSTEM)
        if chineseTextPresent(translated):
            second = translator.ask(
                "Your last attempt left Chinese characters in the output. "
                "Translate this again, rendering every Chinese word in English.\n\n" + source,
                system=SYSTEM,
            )
            if len(CJK.findall(second)) < len(CJK.findall(translated)):
                translated = second
            if chineseTextPresent(translated):
                translated = translateLeftoverFragments(translated)
        return source, translated

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (source, translated) in enumerate(pool.map(translateOne, all_texts), 1):
            with lock:
                table[source] = translated
            print(f"[{i}/{len(all_texts)}] {source[:60]}...\n    -> {translated[:100]}...\n")

    print("=" * 75)
    print("Writing CSV Output Files...")
    print("=" * 75)
    for job in jobs:
        write_outputs(job, table)

    if repaired_fragments:
        print(f"Repaired {len(repaired_fragments)} untranslated fragment(s) in context.")

    left = [t for t in table.values() if chineseTextPresent(t or "")]
    if left:
        print(f"\nWarning: {len(left)} translation(s) still contain Chinese characters.")
    else:
        print("\nAll Chinese characters successfully translated.")

    translator.report()


if __name__ == "__main__":
    main()
