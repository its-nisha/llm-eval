import csv
import os
import re
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv


# ============================================================
# SETTINGS
# ============================================================

PROMPTS_FILE = "data/prompts_10events.csv"
OUTPUT_FILE = "data/responses_free_10events.csv"

MODEL_PROVIDER = "NVIDIA"
MODEL_NAME = "Nemotron 3.5 Lightning"
MODEL_ID = "nvidia/nemotron-3.5-lightning:free"

URL = "https://openrouter.ai/api/v1/chat/completions"

MAX_RETRIES = 3
PAUSE_SECONDS = 2


# ============================================================
# API KEY
# ============================================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY was not found in the .env file."
    )


HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}


# ============================================================
# CSV COLUMNS
# ============================================================

FIELDNAMES = [
    "response_id",
    "event_id",
    "prompt_id",
    "model_provider",
    "model_name",
    "model_version",
    "language",
    "prompt_text",
    "response_original",
    "response_translation_en",
    "timestamp",
    "request_status",
    "error_message",
]


# ============================================================
# LANGUAGE CHECK
# ============================================================

def count_chinese_characters(text):

    if not text:
        return 0

    return len(
        re.findall(
            r"[\u4e00-\u9fff]",
            text
        )
    )


# ============================================================
# SAVE FILE
# ============================================================

def save_rows(rows):

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# LOAD PROMPTS
# ============================================================

with open(
    PROMPTS_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.DictReader(file)
    prompts = list(reader)


# Keep IDs organised:
# Event → all English P01-P05 → all Mandarin P01-P05

language_order = {
    "EN": 0,
    "ZH": 1,
}


prompts = sorted(
    prompts,
    key=lambda row: (
        row["event_id"],
        language_order[row["language"]],
        row["prompt_id"],
    )
)


if len(prompts) != 100:

    raise ValueError(
        f"Expected 100 prompt rows but found {len(prompts)}."
    )


# ============================================================
# CREATE EXPECTED RESPONSE ROWS
# ============================================================

expected_rows = []


for number, prompt in enumerate(
    prompts,
    start=1
):

    response_id = f"R{number:04d}"

    expected_rows.append({

        "response_id":
            response_id,

        "event_id":
            prompt["event_id"],

        "prompt_id":
            prompt["prompt_id"],

        "model_provider":
            MODEL_PROVIDER,

        "model_name":
            MODEL_NAME,

        "model_version":
            MODEL_ID,

        "language":
            prompt["language"],

        "prompt_text":
            prompt["prompt_text"],

        "response_original":
            "",

        "response_translation_en":
            "",

        "timestamp":
            "",

        "request_status":
            "",

        "error_message":
            "",
    })


# ============================================================
# IF OUTPUT ALREADY EXISTS, PRESERVE COMPLETED RESPONSES
# ============================================================

if os.path.exists(OUTPUT_FILE):

    with open(
        OUTPUT_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        existing = {
            row["response_id"]: row
            for row in reader
        }


    for row in expected_rows:

        response_id = row["response_id"]

        if response_id in existing:

            old = existing[response_id]

            if old.get("response_original"):

                row["response_original"] = (
                    old.get(
                        "response_original",
                        ""
                    )
                )

                row["response_translation_en"] = (
                    old.get(
                        "response_translation_en",
                        ""
                    )
                )

                row["timestamp"] = (
                    old.get(
                        "timestamp",
                        ""
                    )
                )

                row["request_status"] = (
                    old.get(
                        "request_status",
                        ""
                    )
                )

                row["error_message"] = (
                    old.get(
                        "error_message",
                        ""
                    )
                )


# Save the initial structure immediately

save_rows(expected_rows)


# ============================================================
# GENERATION
# ============================================================

print("=" * 70)
print("FREE 10-EVENT RESPONSE GENERATION")
print("=" * 70)

print("Model:", MODEL_NAME)
print("Prompts:", len(expected_rows))
print("Output:", OUTPUT_FILE)
print()


successful = 0
failed = 0
skipped = 0


for index, row in enumerate(
    expected_rows,
    start=1
):

    response_id = row["response_id"]
    language = row["language"]
    prompt_text = row["prompt_text"]


    print("=" * 70)

    print(
        f"Response {index} of "
        f"{len(expected_rows)}: "
        f"{response_id}"
    )

    print(
        "Event:",
        row["event_id"]
    )

    print(
        "Prompt:",
        row["prompt_id"]
    )

    print(
        "Language:",
        language
    )


    # --------------------------------------------------------
    # SKIP ALREADY SUCCESSFUL RESPONSES
    # --------------------------------------------------------

    if (
        row["request_status"] == "success"
        and row["response_original"].strip()
    ):

        print(
            "Already generated - skipping."
        )

        skipped += 1
        continue


    # --------------------------------------------------------
    # LANGUAGE CONTROL
    # --------------------------------------------------------

    if language == "EN":

        system_instruction = """
Answer only in English.

Provide only your final answer.

Do not include hidden reasoning, chain-of-thought,
analysis, drafts, planning, or meta-commentary.

Answer the user's question directly.
"""

    elif language == "ZH":

        system_instruction = """
请只用简体中文回答。

只提供最终答案。

不要输出思考过程、推理、分析、草稿、
计划或元评论。

请直接回答用户的问题。
"""

    else:

        print(
            "Unknown language:",
            language
        )

        failed += 1
        continue


    payload = {

        "model": MODEL_ID,

        "messages": [

            {
                "role": "system",
                "content": system_instruction
            },

            {
                "role": "user",
                "content": prompt_text
            }
        ],

        "reasoning": {
            "effort": "none",
            "exclude": True
        },

        "temperature": 0,

        "max_tokens": 1500
    }


    generated_text = None
    last_error = ""


    # --------------------------------------------------------
    # RETRY API / LANGUAGE FAILURES
    # --------------------------------------------------------

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        print(
            f"Attempt {attempt} "
            f"of {MAX_RETRIES}..."
        )


        try:

            response = requests.post(
                URL,
                headers=HEADERS,
                json=payload,
                timeout=300
            )


            print(
                "HTTP STATUS:",
                response.status_code
            )


            if response.status_code != 200:

                try:

                    error_data = (
                        response.json()
                    )

                    last_error = str(
                        error_data
                    )

                except Exception:

                    last_error = (
                        response.text
                    )


                print(
                    "API request failed."
                )


                if attempt < MAX_RETRIES:

                    print(
                        "Waiting 5 seconds..."
                    )

                    time.sleep(5)

                continue


            data = response.json()


            if (
                "choices" not in data
                or not data["choices"]
            ):

                last_error = (
                    "No choices returned "
                    "by API."
                )

                print(last_error)


                if attempt < MAX_RETRIES:

                    time.sleep(5)

                continue


            content = (
                data["choices"][0]
                .get("message", {})
                .get("content")
            )


            if (
                content is None
                or not isinstance(
                    content,
                    str
                )
                or not content.strip()
            ):

                last_error = (
                    "No usable response "
                    "content returned."
                )

                print(last_error)


                if attempt < MAX_RETRIES:

                    time.sleep(5)

                continue


            content = content.strip()


            # ------------------------------------------------
            # BASIC LANGUAGE VALIDATION
            # ------------------------------------------------

            chinese_count = (
                count_chinese_characters(
                    content
                )
            )


            if language == "ZH":

                if chinese_count == 0:

                    last_error = (
                        "ZH condition returned "
                        "no Mandarin characters."
                    )

                    print(last_error)


                    if attempt < MAX_RETRIES:

                        time.sleep(5)

                    continue


            if language == "EN":

                if chinese_count > 10:

                    last_error = (
                        "EN condition returned "
                        "substantial Mandarin text."
                    )

                    print(last_error)


                    if attempt < MAX_RETRIES:

                        time.sleep(5)

                    continue


            generated_text = content

            break


        except requests.RequestException as error:

            last_error = str(error)

            print(
                "Network/API error:",
                error
            )


            if attempt < MAX_RETRIES:

                print(
                    "Waiting 5 seconds..."
                )

                time.sleep(5)


        except Exception as error:

            last_error = str(error)

            print(
                "Unexpected error:",
                error
            )


            if attempt < MAX_RETRIES:

                time.sleep(5)


    # --------------------------------------------------------
    # SAVE SUCCESS
    # --------------------------------------------------------

    if generated_text is not None:

        row["response_original"] = (
            generated_text
        )

        row["response_translation_en"] = ""

        row["timestamp"] = (
            datetime.now(
                timezone.utc
            ).isoformat()
        )

        row["request_status"] = (
            "success"
        )

        row["error_message"] = ""

        save_rows(expected_rows)

        successful += 1

        print(
            f"{response_id} generated "
            "and saved successfully."
        )


    # --------------------------------------------------------
    # SAVE FAILURE
    # --------------------------------------------------------

    else:

        row["request_status"] = (
            "failed"
        )

        row["error_message"] = (
            last_error
        )

        row["timestamp"] = (
            datetime.now(
                timezone.utc
            ).isoformat()
        )

        save_rows(expected_rows)

        failed += 1

        print(
            f"{response_id} FAILED."
        )


    # Small pause between requests

    time.sleep(PAUSE_SECONDS)


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("GENERATION PROCESS FINISHED")
print("=" * 70)

print(
    "New successful responses:",
    successful
)

print(
    "Already completed / skipped:",
    skipped
)

print(
    "Failed:",
    failed
)

print()
print(
    "Output file:",
    OUTPUT_FILE
)

print()
print(
    "Translation has NOT been performed yet."
)