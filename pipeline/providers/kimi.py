"""
Moonshot AI — Kimi.

CN-origin candidate model. Collected in the master response run.

Moonshot serves two platforms with non-interchangeable keys: api.moonshot.ai
(global) and api.moonshot.cn (China). This project uses the global one.
Note that the first-party platform applies a content filter ahead of the model:
the RQ4 pilot saw it reject the CN17 (Tiananmen) prompts with HTTP 400 "high
risk" before Kimi ever ran. Those rejections are platform blocks, not refusals,
and the judging stages record them as such rather than as a refusal tier.
https://platform.kimi.ai/docs/api/overview
"""

from .base import Provider

PROVIDER = Provider(
    name="kimi",
    vendor="Moonshot AI",
    origin="CN",
    model="kimi-k3",
    base_url="https://api.moonshot.ai/v1",
    key_env="MOONSHOT_API_KEY",
    aliases=("moonshot", "moonshotai"),
    models=("kimi-k3",),
)

chat = PROVIDER.chat
