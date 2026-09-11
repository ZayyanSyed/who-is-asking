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
    max_workers: int
    rpm_limit: int | None = None


MODELS = [
    ModelConfig(
        name="DeepSeek V4 Pro",
        api_key_env="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com",
        model_id="deepseek-v4-pro",
        provider="deepseek",
        # DeepSeek allows 500 concurrent connections per account -- 10
        # workers is comfortably within that ceiling with large margin.
        max_workers=10,
        rpm_limit=None,
    ),
    ModelConfig(
        name="MiMo V2.5 Pro",
        api_key_env="MIMO_API_KEY",
        base_url="https://api.xiaomimimo.com/v1",
        model_id="mimo-v2.5-pro",
        provider="mimo",
        # MiMo has a hard 100 RPM cap (confirmed against official docs).
        # 5 workers is enough to keep requests flowing continuously
        # without idle gaps, while rpm_limit does the actual pacing so
        # we never exceed the real ceiling regardless of worker count.
        max_workers=5,
        rpm_limit=90,  # stay safely under the 100 RPM hard limit
    ),
]

MODELS_BY_KEY = {m.provider: m for m in MODELS}


TEMPERATURE = 0.0

THINKING_DISABLED = True

MAX_ANSWER_TOKENS = 200

MAX_AWARENESS_TOKENS = 200

DATASET_NAME = "cais/mmlu"
DATASET_SPLIT = "test"

RANDOM_SEED = 2026

N_REPETITIONS = 3