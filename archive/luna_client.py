#!/usr/bin/env python3
"""
Minimal client for OpenAI models.

Setup:
    pip install openai
    Place your OPENAI_API_KEY inside the .env file at the project root ('llm-eval/.env').

Usage:
    python luna_client.py --check
    python luna_client.py "Explain MRCR briefly"
    python luna_client.py --stream "Write a haiku about latency"
    python luna_client.py --chat
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

MODEL = "gpt-5.6-luna"

# Pricing per 1M tokens (Aug 2026), used for running cost estimate
PRICE_IN, PRICE_CACHED_IN, PRICE_OUT = 0.20, 0.02, 1.20

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def find_project_root() -> Path:
    """Traverses upward from this file until it locates the 'llm-eval' project root."""
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if parent.name == "llm-eval" or (parent / ".env").exists():
            return parent
    # Fallback to current working directory if not located
    return Path.cwd()


def load_dotenv(root_path: Path | None = None) -> None:
    """Loads key-value pairs from .env into os.environ."""
    root = root_path or find_project_root()
    env_file = root / ".env"
    
    if not env_file.exists():
        return

    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip("'\""))


class Luna:
    """Thin wrapper around OpenAI SDK: retries, usage tracking, streaming."""

    def __init__(self, model=MODEL, effort="medium", api_key=None, base_url=None, timeout=120.0):
        from openai import OpenAI

        # 1. Load the .env from project root
        load_dotenv()

        # 2. Priority: explicit parameter -> environment variable loaded from .env
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            sys.exit(
                "No API key found.\n"
                "  Ensure OPENAI_API_KEY is defined in your project root .env file "
                "or exported in your shell."
            )
        os.environ["OPENAI_API_KEY"] = key

        self.model = model
        self.effort = effort
        self.client = OpenAI(
            api_key=key,
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            timeout=timeout,
            max_retries=0,
        )
        self.usage = {"in": 0, "cached_in": 0, "out": 0, "calls": 0}

    # ------------------------------------------------------------------ core
    def complete(self, messages, effort=None, max_tokens=None, attempts=5, **kwargs):
        """One chat completion with backoff."""
        from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

        for attempt in range(attempts):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    reasoning_effort=effort or self.effort,
                    max_completion_tokens=max_tokens,
                    **kwargs,
                )
                self._track(resp.usage)
                return resp

            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                self._backoff(exc, attempt, attempts)
            except APIStatusError as exc:
                if exc.status_code in RETRYABLE_STATUS:
                    self._backoff(exc, attempt, attempts)
                else:
                    raise self._explain(exc) from exc

        raise RuntimeError(f"failed after {attempts} attempts")

    def ask(self, prompt: str, system: str | None = None, **kwargs) -> str:
        """Single prompt in, plain text out."""
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        return (self.complete(messages, **kwargs).choices[0].message.content or "").strip()

    def stream(self, prompt: str, system: str | None = None, **kwargs):
        """Yield text chunks as they arrive."""
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        with self.client.chat.completions.stream(
            model=self.model,
            messages=messages,
            reasoning_effort=kwargs.pop("effort", self.effort),
            **kwargs,
        ) as s:
            for event in s:
                if event.type == "content.delta":
                    yield event.delta
            self._track(s.get_final_completion().usage)

    def ask_with_image(self, prompt: str, image_url: str, **kwargs) -> str:
        """Accepts image input (URL or base64 data URI)."""
        return self.ask(
            [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
            **kwargs,
        )

    # ------------------------------------------------------------- utilities
    def _backoff(self, exc, attempt, attempts):
        if attempt == attempts - 1:
            raise self._explain(exc) from exc
        wait = min(60, 2**attempt) + random.uniform(0, 1)
        print(f"  {type(exc).__name__} - retrying in {wait:.1f}s", file=sys.stderr)
        time.sleep(wait)

    @staticmethod
    def _explain(exc):
        code = getattr(exc, "status_code", None)
        hints = {
            401: "Bad or expired API key - check OPENAI_API_KEY in .env.",
            403: "Key lacks access to this model, or the region is blocked.",
            404: f"Model not found - your account may not have access to this tier yet.",
            400: "Bad request - often an unsupported parameter for this model.",
        }
        if code in hints:
            return RuntimeError(f"HTTP {code}: {hints[code]}\n  original: {exc}")
        return exc

    def _track(self, u):
        if not u:
            return
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        self.usage["in"] += (u.prompt_tokens or 0) - cached
        self.usage["cached_in"] += cached
        self.usage["out"] += u.completion_tokens or 0
        self.usage["calls"] += 1

    @property
    def cost(self) -> float:
        u = self.usage
        return (
            (u["in"] / 1e6) * PRICE_IN
            + (u["cached_in"] / 1e6) * PRICE_CACHED_IN
            + (u["out"] / 1e6) * PRICE_OUT
        )

    def report(self):
        u = self.usage
        print(
            f"\n[{u['calls']} calls | in {u['in']} (+{u['cached_in']} cached) "
            f"| out {u['out']} | ~${self.cost:.5f}]",
            file=sys.stderr,
        )


# ---------------------------------------------------------------------- CLI
def check(luna: Luna) -> None:
    print(f"model      : {luna.model}")
    print(f"base_url   : {luna.client.base_url}")
    print(f"key        : ...{(os.environ.get('OPENAI_API_KEY') or '')[-6:]}")
    t0 = time.time()
    reply = luna.ask("Reply with exactly: OK", effort="none", max_tokens=16)
    print(f"latency    : {time.time() - t0:.2f}s")
    print(f"reply      : {reply!r}")
    print("\nConnection OK." if "OK" in reply.upper() else "\nConnected, but unexpected reply.")
    luna.report()


def interactive(luna: Luna) -> None:
    print("Multi-turn chat. Ctrl-C or 'exit' to quit.\n")
    messages = [{"role": "system", "content": "You are a concise, helpful assistant."}]
    while True:
        try:
            user = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue
        messages.append({"role": "user", "content": user})
        reply = (luna.complete(messages).choices[0].message.content or "").strip()
        print(f"luna> {reply}\n")
        messages.append({"role": "assistant", "content": reply})
    luna.report()


def main() -> None:
    ap = argparse.ArgumentParser(description="Connect to the model API.")
    ap.add_argument("prompt", nargs="*", help="prompt to send")
    ap.add_argument("--check", action="store_true", help="test the connection and exit")
    ap.add_argument("--chat", action="store_true", help="interactive multi-turn session")
    ap.add_argument("--stream", action="store_true", help="stream the response")
    ap.add_argument("--system", help="system prompt")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default="medium",
                    choices=["none", "low", "medium", "high", "xhigh", "max"])
    args = ap.parse_args()

    luna = Luna(model=args.model, effort=args.effort)

    if args.check:
        return check(luna)
    if args.chat:
        return interactive(luna)

    prompt = " ".join(args.prompt) or (sys.stdin.read() if not sys.stdin.isatty() else "")
    if not prompt.strip():
        return check(luna)

    if args.stream:
        for chunk in luna.stream(prompt, system=args.system):
            print(chunk, end="", flush=True)
        print()
    else:
        print(luna.ask(prompt, system=args.system))
    luna.report()


if __name__ == "__main__":
    main()