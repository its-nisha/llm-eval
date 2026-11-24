"""
Mistral AI.

Not a candidate model: Mistral is the RQ1 tier judge. It is reached through
the same provider layer as the candidates, but it is never part of the master
response run.
"""

from .base import Provider

PROVIDER = Provider(
    name="mistral",
    vendor="Mistral AI",
    origin="EU",
    model="mistral-large-2512",
    base_url="https://api.mistral.ai/v1",
    key_env="MISTRAL_API_KEY",
    aliases=("mistralai",),
    models=("mistral-large-2512",),
)

chat = PROVIDER.chat
