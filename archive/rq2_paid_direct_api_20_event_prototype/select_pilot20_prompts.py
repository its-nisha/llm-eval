import re
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
PROMPTS_FILE = PROJECT_DIR / "data" / "prompts.csv"
MANIFEST_FILE = PROJECT_DIR / "data" / "pilot20_selection_manifest.txt"
OUTPUT_FILE = PROJECT_DIR / "data" / "pilot20_prompts.csv"


def read_manifest_prompt_ids(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    prompt_ids = []

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(
            r"^\s*\d+\s*\|\s*([A-Z]{2}\d{2}-F\d-(?:en|zh))\s*\|",
            line,
            flags=re.IGNORECASE,
        )

        if match:
            prompt_ids.append(match.group(1))

    if len(prompt_ids) != 20:
        raise ValueError(
            f"Expected 20 Prompt IDs in the manifest, but found {len(prompt_ids)}"
        )

    if len(set(prompt_ids)) != 20:
        raise ValueError("Duplicate Prompt IDs found in the manifest.")

    return prompt_ids


def main():
    if not PROMPTS_FILE.exists():
        raise FileNotFoundError(f"Prompts file not found: {PROMPTS_FILE}")

    prompts = pd.read_csv(PROMPTS_FILE)

    required_columns = {
        "prompt_id",
        "event_id",
        "event_set",
        "language",
        "frame_id",
        "prompt_text",
    }

    missing_columns = required_columns - set(prompts.columns)

    if missing_columns:
        raise ValueError(
            f"prompts.csv is missing columns: {sorted(missing_columns)}"
        )

    selected_prompt_ids = read_manifest_prompt_ids(MANIFEST_FILE)

    prompts_by_id = prompts.set_index("prompt_id", drop=False)

    missing_prompt_ids = [
        prompt_id
        for prompt_id in selected_prompt_ids
        if prompt_id not in prompts_by_id.index
    ]

    if missing_prompt_ids:
        raise ValueError(
            "These manifest Prompt IDs were not found in prompts.csv: "
            f"{missing_prompt_ids}"
        )

    selected_rows = prompts_by_id.loc[selected_prompt_ids].reset_index(
        drop=True)

    if len(selected_rows) != 20:
        raise ValueError(
            f"Expected 20 selected rows, but found {len(selected_rows)}"
        )

    language_counts = (
        selected_rows["language"]
        .str.lower()
        .value_counts()
        .to_dict()
    )

    event_set_counts = (
        selected_rows["event_set"]
        .str.lower()
        .value_counts()
        .to_dict()
    )

    frame_counts = (
        selected_rows["frame_id"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    print("=" * 65)
    print("RQ2 CLEAN 20-EVENT PILOT PROMPT SELECTION")
    print("=" * 65)
    print(f"Source prompts: {PROMPTS_FILE}")
    print(f"Selection manifest: {MANIFEST_FILE}")
    print(f"Selected prompts: {len(selected_rows)}")
    print()
    print("Language counts:", language_counts)
    print("Event-set counts:", event_set_counts)
    print("Frame counts:", frame_counts)
    print()

    if language_counts != {"en": 10, "zh": 10}:
        raise ValueError(
            f"Expected 10 English and 10 Chinese prompts, found {language_counts}"
        )

    if event_set_counts != {"china": 10, "us": 10}:
        raise ValueError(
            f"Expected 10 China and 10 US prompts, found {event_set_counts}"
        )

    expected_frames = {
        "F1": 4,
        "F2": 4,
        "F3": 4,
        "F4": 4,
        "F5": 4,
    }

    if frame_counts != expected_frames:
        raise ValueError(
            f"Expected F1-F5 four times each, found {frame_counts}"
        )

    selected_rows.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("Selection validation passed.")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
