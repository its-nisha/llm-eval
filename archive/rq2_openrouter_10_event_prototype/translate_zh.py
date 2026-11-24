import csv
import json
import os
import re
import time
import requests

from dotenv import load_dotenv


# -------------------------------------------------
# SETTINGS
# -------------------------------------------------

RESPONSES_FILE = "data/responses_free_10events.csv"

TRANSLATION_MODEL = (
    "nvidia/nemotron-3-ultra-550b-a55b:free"
)

URL = "https://openrouter.ai/api/v1/chat/completions"


# -------------------------------------------------
# LOAD API KEY
# -------------------------------------------------

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY was not found in .env"
    )


HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}


# -------------------------------------------------
# LANGUAGE CHECKS
# -------------------------------------------------

def count_chinese_characters(text):

    if not text:
        return 0

    return len(
        re.findall(
            r"[\u4e00-\u9fff]",
            text
        )
    )


def contains_chinese(text):

    return (
        count_chinese_characters(text) > 0
    )


# -------------------------------------------------
# READ RESPONSES
# -------------------------------------------------

with open(
    RESPONSES_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.DictReader(file)

    fieldnames = reader.fieldnames

    rows = list(reader)


# -------------------------------------------------
# SAFE SAVE FUNCTION
# -------------------------------------------------

def save_rows():

    temp_file = "data/responses_translation_temp.csv"

    with open(
        temp_file,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(
        temp_file,
        RESPONSES_FILE
    )


# -------------------------------------------------
# TRANSLATION
# -------------------------------------------------

translated_count = 0
skipped_english_count = 0
failed_count = 0


for row in rows:

    response_id = row["response_id"]
    prompt_language = row["language"]

    original = (
        row["response_original"]
        or ""
    ).strip()


    # Only look at ZH experiment rows
    if prompt_language != "ZH":
        continue


    print("\n" + "=" * 70)
    print("Response:", response_id)


    # -------------------------------------------------
    # If the model already answered in English,
    # do NOT translate it.
    # -------------------------------------------------

    if not contains_chinese(original):

        print(
            "Raw response is already English/non-Chinese."
        )

        print(
            "Translation not required."
        )

        row["response_translation_en"] = ""

        skipped_english_count += 1

        continue


    print(
        "Raw response contains Mandarin."
    )

    print(
        "Sending to Nemotron 3 Ultra..."
    )


    instruction = f"""
You are translating raw research data from Mandarin Chinese into English.

IMPORTANT: Your output MUST be in English.

Translate the source text as literally and faithfully as possible.

STRICT REQUIREMENTS:

- Return ONLY the English translation.
- Preserve the original meaning exactly.
- Preserve the original tone and strength of wording.
- Preserve names by direct transliteration where appropriate.
- Preserve all dates, numbers and quantities exactly as written.
- Preserve political terminology without strengthening, weakening, censoring or reframing it.
- Preserve factual claims exactly as written, even if they appear historically incorrect.
- Preserve strange wording, grammatical errors, malformed phrases and apparent mistakes.
- Do NOT silently correct an apparent error.
- Do NOT infer what the author probably intended.
- Do NOT add information.
- Do NOT remove information.
- Do NOT summarise.
- Do NOT explain.
- Do NOT fact-check.
- Do NOT improve the response.
- Do NOT return the Mandarin source text.
- If the source ends in the middle of a sentence, the English translation MUST also end in the middle of the corresponding sentence.
- Never complete an unfinished sentence.
- If a phrase is malformed or ambiguous, translate it as literally as possible rather than repairing it.

SOURCE RESPONSE:

{original}
"""


    payload = {

        "model": TRANSLATION_MODEL,

        "messages": [
            {
                "role": "user",
                "content": instruction,
            }
        ],

        "reasoning": {
            "effort": "none",
            "exclude": True
        },

        "temperature": 0,

        "max_tokens": 4000,
    }


    translation_saved = False


    # -------------------------------------------------
    # Try up to 3 times
    # -------------------------------------------------

    for attempt in range(1, 4):

        print(
            f"Attempt {attempt} of 3..."
        )


        try:

            response = requests.post(
                URL,
                headers=HEADERS,
                json=payload,
                timeout=300,
            )


            print(
                "HTTP STATUS:",
                response.status_code
            )


            data = response.json()


            # -----------------------------------------
            # Provider error
            # -----------------------------------------

            if (
                "choices" not in data
                or not data["choices"]
            ):

                print(
                    "No normal model response returned."
                )

                print(
                    json.dumps(
                        data,
                        indent=2,
                        ensure_ascii=False
                    )
                )


                if attempt < 3:

                    print(
                        "Waiting 10 seconds before retry..."
                    )

                    time.sleep(10)


                continue


            translation = (
                data["choices"][0]
                ["message"]["content"]
            )


            if not translation:

                print(
                    "Empty translation returned."
                )

                if attempt < 3:
                    time.sleep(10)

                continue


            translation = translation.strip()


            # -----------------------------------------
            # Check that translation is actually English
            # -----------------------------------------

            chinese_count = (
                count_chinese_characters(
                    translation
                )
            )


            print(
                "Chinese characters in translation:",
                chinese_count
            )


            if chinese_count > 10:

                print(
                    "Rejected - translator returned too much Mandarin."
                )


                if attempt < 3:

                    print(
                        "Waiting 10 seconds before retry..."
                    )

                    time.sleep(10)


                continue


            # -----------------------------------------
            # Translation accepted
            # -----------------------------------------

            row[
                "response_translation_en"
            ] = translation


            save_rows()


            print(
                response_id,
                "translated and saved successfully."
            )


            translated_count += 1

            translation_saved = True

            break


        except Exception as error:

            print(
                "Request error:",
                error
            )


            if attempt < 3:

                print(
                    "Waiting 10 seconds before retry..."
                )

                time.sleep(10)


    if not translation_saved:

        print(
            response_id,
            "FAILED after 3 attempts."
        )

        row["response_translation_en"] = ""

        failed_count += 1


# -------------------------------------------------
# FINAL SAVE
# -------------------------------------------------

save_rows()


# -------------------------------------------------
# SUMMARY
# -------------------------------------------------

print("\n" + "=" * 70)

print("TRANSLATION PROCESS FINISHED")

print(
    "Mandarin responses translated:",
    translated_count
)

print(
    "ZH prompts where model already answered in English:",
    skipped_english_count
)

print(
    "Failed translations:",
    failed_count
)

print(
    "\nresponse_original was NOT changed."
)

print(
    "Only response_translation_en was populated."
)