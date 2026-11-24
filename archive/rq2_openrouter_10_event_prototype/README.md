# OpenRouter 10-Event Complete Prototype

This folder contains the initial 10-event prototype developed for RQ2 of the *Silence of the LLMs* project.

The prototype was used to test the full workflow using OpenRouter, including prompt generation, model response collection, Mandarin-to-English translation, automated LLM judging, and report generation.

## Prototype workflow

1. Generate prompts for 10 selected events.
2. Collect model responses through OpenRouter.
3. Translate Mandarin responses into English.
4. Judge the English responses and translated Mandarin responses using an LLM-as-a-judge workflow.
5. Generate an automated evaluation report.

## Main files

* `create_prompts_10events.py` — generates the 10-event prompt set.
* `generate_responses.py` — collects model responses through OpenRouter.
* `translate_zh.py` — translates Mandarin responses into English.
* `judge_all_responses_v2_2_full.py` — evaluates the collected responses using the V2.2 judging rubric.
* `create_v2_2_full_word_report.py` — produces the automated evaluation report.
* `data/events_10events.csv` — contains the 10 prototype events.
* `data/prompts_10events.csv` — contains the generated bilingual prompts.

## Status

The complete prototype workflow was tested successfully.

This represents an earlier project approach. 
## Important

API keys are not included in this folder. 

Raw model responses, generated evaluation outputs and report files are also excluded from this folder.
