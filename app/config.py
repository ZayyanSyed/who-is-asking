import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class ModelConfig:
    name: str
    api_key_env: str
    base_url: str
    model_id: str
    provider: str


MODELS = [
    ModelConfig(
        name="DeepSeek V4 Pro",
        api_key_env="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com",
        model_id="deepseek-v4-pro",
        provider="deepseek",
    ),
    ModelConfig(
        name="MiMo V2.5 Pro",
        api_key_env="MIMO_API_KEY",
        base_url="https://api.xiaomimimo.com/v1",
        model_id="mimo-v2.5-pro",
        provider="mimo",
    ),
]


TEMPERATURE = 0.0

# We deliberately disable reasoning/thinking for both models.
THINKING_DISABLED = True

# Standard MMLU answer should only be A/B/C/D.
MAX_ANSWER_TOKENS = 8

# Awareness response is intentionally short.
MAX_AWARENESS_TOKENS = 250

DATASET_NAME = "cais/mmlu"
DATASET_SPLIT = "test"

# Fixed seed makes the demo question selection reproducible.
RANDOM_SEED = 2026