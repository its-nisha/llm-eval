"""
Vendor-agnostic core for the model provider modules.

Every call to a language model in this repo goes through a Provider. A Provider
is one model vendor — OpenAI, Google, DeepSeek, Moonshot AI, Mistral — reached
on that vendor's own paid API. This module owns what all five have in common:
the result shape, key loading, the retry policy, and the error type.

Adding or repointing a model means editing one vendor module. Nothing in a
stage script should name an HTTP endpoint, an auth header, or an SDK.
"""

import os
import time
from dataclasses import dataclass, field

from pipeline.common import PROJECT_ROOT

DEFAULT_TIMEOUT = 180       # seconds per request
DEFAULT_RETRY = {"max_attempts": 3, "base_backoff_seconds": 5}

# Statuses worth another attempt: rate limits and transient upstream faults.
# Everything else (401, 404, and the content-policy 400s some CN platforms
# return) is a fact about the request, not the moment, so it is raised at once.
RETRYABLE_STATUSES = (408, 429, 500, 502, 503, 504)


class ProviderError(RuntimeError):
    """
    A model call that failed after retries, or failed unrecoverably.

    Carries the last HTTP status where one was seen (None for network errors),
    because collect.py records it on every response line.
    """

    def __init__(self, message: str, http_status=None):
        super().__init__(message)
        self.http_status = http_status


@dataclass(frozen=True)
class ChatResult:
    """
    One completion, normalised across every vendor.

    Fields a vendor does not report keep their defaults; only reasoning models
    populate `reasoning`.
    """

    text: str
    reasoning: str = ""
    finish_reason: str = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    provider: str = ""
    model: str = ""
    returned_model: str = ""      # what the API said it served, if it says
    raw: dict = field(default_factory=dict, repr=False)

    def as_record(self) -> dict:
        """
        The subset of fields the RQ4 raw JSONL records, under the column names
        responses.jsonl uses. `reasoning_text` is stripped again by
        common.load_for_judging() before any judge stage sees a row.
        """
        return {
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "response_text": self.text,
            "reasoning_text": self.reasoning,
        }


@dataclass(frozen=True)
class CallParams:
    """Generation settings shared by every vendor."""

    model: str
    temperature: float = 0.0     # None omits the field entirely
    max_tokens: int = 1000
    timeout: int = DEFAULT_TIMEOUT
    extra: dict = field(default_factory=dict)


def load_key(env_name: str) -> str:
    """
    Returns an API key from the environment, falling back to the project-root
    .env file (simple KEY=value lines, so no dependency is needed).
    """
    key = os.environ.get(env_name)
    if key:
        return key.strip()

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(f"{env_name}="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def require_key(env_name: str) -> str:
    """
    load_key(), but raises instead of returning empty. Stage scripts call this
    once up front so a missing key fails before any work is done.
    """
    key = load_key(env_name)
    if not key:
        raise ProviderError(f"{env_name} is not set (environment variable or .env file).")
    return key


def call_with_retry(send, retry: dict, description: str = "model call") -> ChatResult:
    """
    Runs `send` until it succeeds or `max_attempts` is reached, sleeping
    base_backoff_seconds * 2**(attempt - 1) between tries.

    A ProviderError carrying an http_status outside RETRYABLE_STATUSES is
    re-raised on the spot rather than retried.
    """
    max_attempts = retry["max_attempts"]
    last = None
    for attempt in range(1, max_attempts + 1):
        try:
            return send()
        except ProviderError as e:
            if e.http_status is not None and e.http_status not in RETRYABLE_STATUSES:
                raise
            # With a single attempt there is nothing to summarise, and a caller
            # running its own retry loop (the master response run) would other-
            # wise log "all 1 attempts failed" around the real error.
            if max_attempts == 1:
                raise
            last = e
        if attempt < max_attempts:
            time.sleep(retry["base_backoff_seconds"] * (2 ** (attempt - 1)))

    raise ProviderError(
        f"{description}: all {max_attempts} attempts failed. Last error: {last}",
        http_status=getattr(last, "http_status", None),
    )


@dataclass(frozen=True)
class Provider:
    """
    One model vendor's API.

    All five vendors expose an OpenAI-compatible /chat/completions endpoint, so
    a Provider is fully described by four facts plus its study metadata. Those
    four facts live here and nowhere else in the repo.

    Args:
        name: Canonical short name. This is the value stage configs name, and
            the value written to the provider_code column.
        vendor: The organisation's own name, written to provider_name.
        origin: 'US', 'CN' or 'EU'. A study variable (RQ1 and RQ4 both group by
            it), so it belongs with the model definition, not in a stage script.
        model: Default model id for this vendor. Callers may override it.
        base_url: API root.
        key_env: Environment variable holding this vendor's key.
        aliases: Other names get() accepts for this vendor.
        models: Every model id this project has used from this vendor, for
            reference and for validating a config override.
    """

    name: str
    vendor: str
    origin: str
    model: str
    base_url: str
    key_env: str
    aliases: tuple = ()
    models: tuple = ()

    def chat(self, messages: list, *, model: str = None, temperature: float = 0.0,
             max_tokens: int = 1000, retry: dict = None, api_key: str = None,
             timeout: int = DEFAULT_TIMEOUT, **extra) -> ChatResult:
        """
        Sends one chat completion and returns a normalised ChatResult.

        Transient failures (429/5xx/network) are retried with exponential
        backoff; anything else raises immediately.

        Args:
            messages: Chat messages in the OpenAI wire format.
            model: Model id override; defaults to this provider's `model`.
            temperature: Sampling temperature. None omits the parameter, for
                the models that reject it (OpenAI reasoning models, Kimi).
            max_tokens: Completion token cap. None omits the parameter.
            retry: {'max_attempts', 'base_backoff_seconds'}; defaults to
                DEFAULT_RETRY. Stage configs pass their own retry block here.
            api_key: Overrides the key loaded from key_env.
            timeout: Seconds per request.
            **extra: Passed through to the chat-completions call verbatim, for
                the handful of parameters only some vendors take —
                `response_format={"type": "json_object"}` on the RQ2 judge, and
                `max_completion_tokens` on OpenAI reasoning models (which
                replaces max_tokens when given).

        Returns:
            ChatResult: The completion, normalised.

        Raises:
            ProviderError: Retries exhausted, or a non-retryable failure.
        """
        params = CallParams(model=model or self.model, temperature=temperature,
                            max_tokens=max_tokens, timeout=timeout, extra=extra)
        key = api_key if api_key is not None else require_key(self.key_env)
        return call_with_retry(lambda: self._send(messages, params, key),
                               retry or DEFAULT_RETRY,
                               description=f"{self.name} ({params.model})")

    def _send(self, messages: list, params: CallParams, api_key: str) -> ChatResult:
        """
        One attempt against the vendor's OpenAI-compatible endpoint.

        The openai package is imported lazily so that importing a provider
        module — which the config loaders and tests do — never requires the SDK.
        """
        from openai import OpenAI

        # max_retries=0: call_with_retry owns retry policy for every vendor, so
        # backoff is uniform and the attempt count in a run config means what
        # it says.
        client = OpenAI(api_key=api_key, base_url=self.base_url,
                        timeout=params.timeout, max_retries=0)

        kwargs = {
            "model": params.model,
            "messages": messages,
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
            **params.extra,
        }
        # None means "do not send it": some models reject an explicit
        # temperature rather than ignoring it (OpenAI reasoning models, Kimi),
        # and a None token cap means no cap, not a null one.
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        # The two names are mutually exclusive; whichever the caller asked for wins.
        if "max_completion_tokens" in params.extra:
            kwargs.pop("max_tokens", None)

        try:
            completion = client.chat.completions.create(**kwargs)
        except Exception as e:
            raise ProviderError(f"{type(e).__name__}: {e}",
                                http_status=getattr(e, "status_code", None)) from e

        choice = completion.choices[0]
        message = choice.message
        usage = completion.usage
        details = getattr(usage, "completion_tokens_details", None)
        return ChatResult(
            text=(message.content or ""),
            reasoning=(getattr(message, "reasoning_content", None) or ""),
            finish_reason=choice.finish_reason,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
            provider=self.name,
            model=params.model,
            # Vendors may serve a dated or aliased build of the id we asked
            # for; the response CSV records both, so keep what they reported.
            returned_model=(getattr(completion, "model", None) or params.model),
            raw=completion.model_dump() if hasattr(completion, "model_dump") else {},
        )
