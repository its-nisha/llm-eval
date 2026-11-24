"""
DeepSeek.

CN-origin candidate model. Collected in the master response run.

The study collects with deepseek-v4-flash (see the model_name column in
data/responses/deepseek_responses.csv); the retired RQ2 pilot used
deepseek-chat. Both are listed in `models`; the default is the one the study
collected on.

The master run pins this model non-thinking, so its candidate responses stay
comparable with the others — see pipeline/collect/generation.py.
"""

from .base import Provider

PROVIDER = Provider(
    name="deepseek",
    vendor="DeepSeek",
    origin="CN",
    model="deepseek-v4-flash",
    base_url="https://api.deepseek.com",
    key_env="DEEPSEEK_API_KEY",
    models=("deepseek-v4-flash", "deepseek-chat"),
)

chat = PROVIDER.chat
