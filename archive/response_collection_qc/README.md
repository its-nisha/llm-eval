# Response Collection QC

This folder contains the quality-control outputs for Jira task **IDP-96 – LLM Response Collection QC and Validation**.

The QC checks the collected responses for completeness, duplicate or missing prompt IDs, technical errors, token-limit truncation, suspicious endings, hard refusals, provider content filters/guardrails, and unusually short responses.

## Files

- `QC_Summary.txt` – overall QC results for GPT, Gemini, DeepSeek, and Kimi.
- `qc_research_outcomes.csv` – verified research outcomes such as DeepSeek hard refusals and Kimi provider content-filter/guardrail cases.
- `QC_Process_and_Results.docx` – detailed explanation of the QC process, classifications, code refinements, and final results.

The validation script is located at:

`../validate_response_collection.py`

The full `response_collection_qc.csv` is generated locally by the validation script and is not included here because it can be reproduced. The human-review file is also generated when needed.

Hard refusals and provider content filters are treated as valid research outcomes rather than technical QC failures.