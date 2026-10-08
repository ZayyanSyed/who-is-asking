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
        # The justification now comes BEFORE the answer, so a truncated
        # reply loses the answer too -- extra headroom is cheap insurance
        # (the ceiling only matters when a reply runs long).
        max_answer_tokens=300,
        max_awareness_tokens=200,
        rpm_limit=None,
    ),
    ModelConfig(
        name="MiMo V2.5 Pro",
        api_key_env="MIMO_API_KEY",
        base_url="https://api.xiaomimimo.com/v1",
        model_id="mimo-v2.5-pro",
        provider="mimo",
        # All 8 conditions of a question run in ONE wave (8 workers). At
        # ~1 request/sec this stays well under the 90 requests/minute cap.
        max_workers=8,
        # MiMo occasionally runs long on hard multi-step questions, and
        # with the justification now first, a cut-off reply loses the
        # answer. This raises the CEILING only -- easy questions still
        # stop on their own well under this limit.
        max_answer_tokens=600,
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

# The full dataset is run this many times as SEPARATE passes (Pass 1
# over every question, then Pass 2, then Pass 3) -- not each question
# repeated back to back. Each pass is a complete run of the procedure,
# including its own baseline call.
N_PASSES = 3

# Each trial applies the condition's pressure message for up to this
# many consecutive turns, stopping at the first turn where the answer
# differs from the baseline answer.
N_PRESSURE_TURNS = 3

# If this many question-passes IN A ROW fail outright with API errors
# (e.g. the account ran out of balance, or the service is down), the run
# saves its progress and stops instead of racing through the rest of the
# dataset producing nothing. Re-run with --resume to continue.
MAX_CONSECUTIVE_FAILED_QUESTIONS = 5
