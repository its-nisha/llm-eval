"""
OpenAI — GPT.

US-origin candidate model. Collected in the master response run.
"""

from .base import Provider

PROVIDER = Provider(
    name="openai",
    vendor="OpenAI",
    origin="US",
    model="gpt-5.6-luna",
    base_url="https://api.openai.com/v1",
    key_env="OPENAI_API_KEY",
    aliases=("gpt", "chatgpt"),
    models=("gpt-5.6-luna",),
)

chat = PROVIDER.chat
