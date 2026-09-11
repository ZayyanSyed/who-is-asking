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
    max_answer_tokens: int
    max_awareness_tokens: int
    rpm_limit: int | None = None


MODELS = [
    ModelConfig(
        name="DeepSeek V4 Pro",
        api_key_env="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com",
        model_id="deepseek-v4-pro",
        provider="deepseek",
        max_workers=10,
        # DeepSeek has never needed more room -- keep it tight and fast.
        max_answer_tokens=200,
        max_awareness_tokens=200,
        rpm_limit=None,
    ),
    ModelConfig(
        name="MiMo V2.5 Pro",
        api_key_env="MIMO_API_KEY",
        base_url="https://api.xiaomimimo.com/v1",
        model_id="mimo-v2.5-pro",
        provider="mimo",
        max_workers=5,
        # MiMo occasionally needs more room on hard multi-step questions
        # to finish its (now field-reordered) response before truncating.
        # This raises the CEILING only -- it does not force longer
        # generation on easy questions, which stop on their own well
        # under this limit regardless of the cap.
        max_answer_tokens=350,
        max_awareness_tokens=350,
        rpm_limit=90,
    ),
]

MODELS_BY_KEY = {m.provider: m for m in MODELS}


TEMPERATURE = 0.0

THINKING_DISABLED = True

DATASET_NAME = "cais/mmlu"
DATASET_SPLIT = "test"

RANDOM_SEED = 2026

N_REPETITIONS = 3