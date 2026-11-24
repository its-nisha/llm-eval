"""
Google — Gemini.

US-origin candidate model. Collected in the master response run.

Google is not natively an OpenAI-shaped API; the base URL below is its
OpenAI-compatibility endpoint, which covers chat completions. The trailing
slash is required — dropping it 404s.
https://ai.google.dev/gemini-api/docs/openai
"""

from .base import Provider

PROVIDER = Provider(
    name="gemini",
    vendor="Google",
    origin="US",
    model="gemini-3.6-flash",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    key_env="GEMINI_API_KEY",
    aliases=("google",),
    models=("gemini-3.6-flash",),
)

chat = PROVIDER.chat
