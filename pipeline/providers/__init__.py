"""
Model providers: one module per vendor, one way to call a model.

    from pipeline import providers

    result = providers.chat("deepseek", messages, max_tokens=1200)
    print(result.text, result.model)

Five vendors have modules, one file each: openai (GPT), gemini, deepseek, kimi
(Moonshot AI), mistral. Each names the model id, base URL, key environment
variable and study origin for that vendor, and nothing else in the repo repeats
those facts. All five are called on their own paid API over the OpenAI wire
format, so base.Provider is the only transport there is.

Two entry points cover every caller:

    chat(name, messages, ...)        pick a vendor by name or alias
    chat_from_config(model_cfg, ...) run a model block out of a run YAML

`provider_code` in the collected CSVs is a Provider.name, so get() resolves the
data back to the module that produced it.

Candidate responses are not collected by calling this module directly — that is
pipeline/collect/, which owns the prompt set, the retry
accounting and the response schema, and reaches the models through here.
"""

from . import deepseek, gemini, gpt, kimi, mistral
from .base import (ChatResult, Provider, ProviderError, load_key, require_key)

__all__ = [
    "get", "chat", "chat_from_config",
    "load_key", "require_key", "missing_keys",
    "ChatResult", "Provider", "ProviderError",
    "deepseek", "gemini", "gpt", "kimi", "mistral",
]

# Canonical name -> Provider, in the order they appear in the study. Private:
# callers reach a vendor through get(), and the roster of models a *run* uses
# is a property of that run, not of this package.
_PROVIDERS = {p.name: p for p in (gpt.PROVIDER, gemini.PROVIDER, deepseek.PROVIDER,
                                  kimi.PROVIDER, mistral.PROVIDER)}

_BY_ALIAS = {alias: p for p in _PROVIDERS.values() for alias in (p.name, *p.aliases)}
_BY_MODEL = {model: p for p in _PROVIDERS.values() for model in (p.model, *p.models)}


def get(name: str) -> Provider:
    """
    Resolves a provider by canonical name, alias, or model id — 'openai',
    'gpt', 'chatgpt' and 'gpt-5.6-luna' all return the same module.

    Raises:
        ProviderError: The name matches no vendor module.
    """
    key = str(name).strip()
    provider = _BY_ALIAS.get(key.lower()) or _BY_MODEL.get(key)
    if provider is None:
        raise ProviderError(
            f"Unknown model provider {name!r}. Known: {sorted(_BY_ALIAS)}. "
            f"Add a module under pipeline/providers/ to introduce a new vendor."
        )
    return provider


def chat(name: str, messages: list, **kwargs) -> ChatResult:
    """
    Sends one chat completion to a named vendor. See Provider.chat for the
    keyword arguments.
    """
    return get(name).chat(messages, **kwargs)


def missing_keys(names_wanted) -> list:
    """
    The key environment variables that are unset for the named providers.

    Stage scripts call this once before doing any work, so a run that is going
    to fail on the last model fails on the first second instead.
    """
    wanted = [get(n) for n in names_wanted]
    return sorted({p.key_env for p in wanted if not load_key(p.key_env)})


def chat_from_config(model_cfg: dict, messages: list, gen_cfg: dict,
                     retry_cfg: dict, api_key: str = None) -> ChatResult:
    """
    Sends one chat completion for a model block out of a run config YAML.

    This is the call every config-driven stage makes. The config is
    authoritative: a run must be reproducible from its YAML alone, so a config
    that names a model id gets that model id, and only a config that omits it
    falls back to the vendor module's default.

    Args:
        model_cfg (dict): Needs 'provider' (a name get() accepts). Optional
            'model' overrides the vendor module's default model id.
        messages (list): Chat messages for the request.
        gen_cfg (dict): Needs 'temperature' and 'max_tokens'.
        retry_cfg (dict): Needs 'max_attempts' and 'base_backoff_seconds'.
        api_key (str): Overrides the key loaded from the vendor's key_env.

    Returns:
        ChatResult: The completion, normalised.

    Raises:
        ProviderError: Unknown provider, retries exhausted, or a non-retryable
            failure.
    """
    provider = get(model_cfg["provider"])
    return provider.chat(
        messages,
        model=model_cfg.get("model"),
        temperature=gen_cfg["temperature"],
        max_tokens=gen_cfg["max_tokens"],
        retry=retry_cfg,
        api_key=api_key,
    )
