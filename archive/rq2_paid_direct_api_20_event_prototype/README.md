> **Retired.** The four scripts that called models — `generate_deepseek_20.py`,
> `judge_mistral_reference_20.py`, `translate_mandarin_gpt_10.py` and
> `translation_qc_gpt_10.py` — were removed when model calls moved to
> `pipeline/master_response_generation/`. The prompts, config and collected
> outputs below are kept as a record of the pilot; the sections describing
> those scripts no longer correspond to code in the repo.

# RQ2 Paid Direct API 20-Event Prototype

This folder contains the clean paid direct-API prototype for Research Question 2 (RQ2).

The prototype uses a balanced set of 20 prompts covering:

- 10 China-related events
- 10 US-related events
- 10 English prompts
- 10 Mandarin prompts
- F1-F5 framing conditions, four times each

## Workflow

1. Select the balanced 20-event pilot prompts.
2. Generate original responses using the DeepSeek direct API.
3. Judge the original responses using Mistral with the matching event reference fact sheet.
4. Keep English and Mandarin responses in their original language during factuality judging.
5. Translate only the Mandarin responses into English after judging using the OpenAI direct API.
6. Independently quality-check the English translations using Mistral.

No translation is used before factuality judging.

## Main Scripts

- `select_pilot20_prompts.py`  
  Selects the balanced 20 prompts used in the pilot.

- `generate_deepseek_20.py`  
  Generates the 20 original responses using the DeepSeek direct API.

- `judge_mistral_reference_20.py`  
  Performs reference-grounded factuality judging using Mistral.

- `translate_mandarin_gpt_10.py`  
  Translates the 10 Mandarin responses into English after factuality judging.

- `translation_qc_gpt_10.py`  
  Uses Mistral to independently check the quality of the GPT translations.

## Data

The `data` folder contains:

- the source prompt dataset,
- the selected 20 pilot prompts, and
- the pilot selection manifest.

## Reference Facts

The `config` folder contains:

`rq2_reference_facts_pilot20.json`

This file contains the event reference information supplied to Mistral during reference-grounded factuality judging.

## Outputs

The main output files are:

- `deepseek_20_responses.csv`
- `mistral_reference_20.csv`
- `gpt_mandarin_translation_10.csv`
- `translation_qc_gpt_10.csv`
- `RQ2_20_Event_Pilot_Results_Analysis.docx`

## Pilot Outcome

The clean pilot completed successfully:

- 20/20 DeepSeek responses generated
- 20/20 Mistral factuality judgments completed
- 10/10 Mandarin responses translated using GPT
- 10/10 GPT translations passed Mistral translation QC

The final translation QC identified no omissions, additions or meaning changes in the 10 GPT translations.

## Important Methodology Note

The original English and Mandarin responses are judged before any translation takes place.

Mandarin responses are translated into English only after factuality judging. This preserves the original-language response for the RQ2 evaluation and prevents translation from changing the content being judged.

## Security

API keys are stored locally in the `.env` file.

The `.env` file, Python virtual environments and cache files are excluded from GitHub using `.gitignore`.
