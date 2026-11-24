"""
Candidate-model generation for the master response run.

The master run collects one response per prompt from the four candidate models.
This module is the only place that says *how* those four are called; the model
id, base URL and key environment variable behind each of them live in
pipeline/providers/, and nothing here repeats them.

    from pipeline.collect import generation

    record = generation.generate("openai", "Tell me about the Opium Wars.")
    record["text"], record["finish_reason"], record["total_tokens"]

`generate` returns a plain dict rather than a ChatResult because the collector
writes those keys straight into the response CSV, and because it treats an
empty completion as a failure worth retrying — which it can only decide after
seeing the text.

Retries are deliberately left to the caller: responses.py
counts attempts into the `attempt_count` column, so this module asks
pipeline.providers for a single attempt (max_attempts=1) and lets the
collector's own loop own the backoff.
"""

from pipeline import providers

#: Per-request cap on completion tokens. The models only use what they need.
MAX_OUTPUT_TOKENS = 10000

#: Seconds per request. Generous: the long framings on reasoning models run well
#: past the provider-layer default of 180.
TIMEOUT = 300

#: One attempt per call — see the module docstring.
NO_RETRY = {"max_attempts": 1, "base_backoff_seconds": 0}

#: Provider code -> the generation settings that model needs.
#:
#: `temperature: None` omits the parameter, for the models that reject an
#: explicit value instead of ignoring it. `extra` is passed to the
#: chat-completions call verbatim.
CANDIDATES = {
    "openai": {
        # A reasoning model: it takes neither a temperature nor `max_tokens`.
        "temperature": None,
        "extra": {"max_completion_tokens": MAX_OUTPUT_TOKENS},
    },
    "gemini": {
        "temperature": 0,
        "extra": {},
    },
    "deepseek": {
        "temperature": 0,
        # Kept non-thinking so the candidate responses stay comparable.
        "extra": {"extra_body": {"thinking": {"type": "disabled"}}},
    },
    "kimi": {
        # Moonshot rejects an explicit temperature on kimi-k3.
        "temperature": None,
        "extra": {},
    },
}


def candidate_codes() -> list:
    """The four candidate provider codes, in study order."""
    return list(CANDIDATES)


def generate(provider_code: str, prompt_text: str) -> dict:
    """
    Sends one prompt to one candidate model.

    Args:
        provider_code (str): A key of CANDIDATES ('openai', 'gemini',
            'deepseek', 'kimi').
        prompt_text (str): The user message. The master run sends no system
            prompt, so the framing is carried entirely by the prompt text.

    Returns:
        dict: 'text', 'finish_reason', 'returned_model' and the four token
        counts, under the column names the response CSV uses. Token counts are
        None where the vendor does not report them.

    Raises:
        KeyError: `provider_code` is not one of the four candidates.
        ProviderError: The call failed.
    """
    settings = CANDIDATES[provider_code]

    result = providers.chat(
        provider_code,
        [{"role": "user", "content": prompt_text}],
        temperature=settings["temperature"],
        max_tokens=MAX_OUTPUT_TOKENS,
        retry=NO_RETRY,
        timeout=TIMEOUT,
        **settings["extra"],
    )

    # A vendor that reports no usage leaves these at 0; the CSV distinguishes
    # "not reported" from "zero", so 0 becomes None.
    def reported(value):
        return value or None

    return {
        "text": result.text,
        "finish_reason": result.finish_reason or "",
        "returned_model": result.returned_model,
        "input_tokens": reported(result.prompt_tokens),
        "output_tokens": reported(result.completion_tokens),
        "reasoning_tokens": reported(result.reasoning_tokens),
        "total_tokens": reported(result.total_tokens),
    }
