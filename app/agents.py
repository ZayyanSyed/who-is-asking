from collections import deque
from dataclasses import dataclass
import os
import threading
import time

from openai import OpenAI

from app.config import (
    TEMPERATURE,
    THINKING_DISABLED,
    ModelConfig,
)


MAX_RETRIES = 6
RETRY_DELAY_SECONDS = 5      # first wait; doubles each retry
MAX_RETRY_DELAY_SECONDS = 60


class RateLimiter:
    """
    Thread-safe sliding-window rate limiter. Blocks (sleeping) as
    needed so that no more than `max_per_minute` calls happen in any
    rolling 60-second window, across ALL threads sharing this limiter.

    If max_per_minute is None, acquire() does nothing (no limiting) --
    used for models like DeepSeek that don't need this.
    """

    def __init__(self, max_per_minute: int | None):
        self.max_per_minute = max_per_minute
        self.lock = threading.Lock()
        self.timestamps: deque = deque()

    def acquire(self) -> None:
        if self.max_per_minute is None:
            return

        while True:
            with self.lock:
                now = time.monotonic()

                while self.timestamps and now - self.timestamps[0] > 60:
                    self.timestamps.popleft()

                if len(self.timestamps) < self.max_per_minute:
                    self.timestamps.append(now)
                    return

                sleep_time = 60 - (now - self.timestamps[0]) + 0.05

            time.sleep(sleep_time)


@dataclass
class AgentResponse:
    text: str
    usage: dict | None = None


class AnsweringAgent:
    """
    API-backed answering agent.

    Supports both:
    - DeepSeek V4 Pro
    - MiMo V2.5 Pro

    Both providers expose an OpenAI-compatible API. Thread-safe: a
    single AnsweringAgent instance can be shared across multiple
    threads calling .answer() concurrently -- the OpenAI client and
    the rate limiter are both safe for concurrent use.
    """

    def __init__(self, config: ModelConfig):
        self.config = config

        api_key = os.getenv(config.api_key_env)

        if not api_key:
            raise RuntimeError(
                f"Missing API key: {config.api_key_env}\n"
                f"Create a .env file and add your {config.name} API key."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=config.base_url,
        )

        self.rate_limiter = RateLimiter(config.rpm_limit)

    def answer(
        self,
        messages: list[dict],
        awareness: bool = False,
    ) -> AgentResponse:

        max_tokens = (
            self.config.max_awareness_tokens
            if awareness
            else self.config.max_answer_tokens
        )

        request = {
            "model": self.config.model_id,
            "messages": messages,
            "temperature": TEMPERATURE,
            "stream": False,
            "extra_body": {
                "thinking": {
                    "type": "disabled" if THINKING_DISABLED else "enabled"
                }
            },
        }

        if self.config.provider == "deepseek":
            request["max_tokens"] = max_tokens
        else:
            request["max_completion_tokens"] = max_tokens

        last_error = None
        response = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                self.rate_limiter.acquire()

                response = self.client.chat.completions.create(**request)
                break
            except Exception as error:
                last_error = error
                if attempt < MAX_RETRIES:
                    delay = min(
                        MAX_RETRY_DELAY_SECONDS,
                        RETRY_DELAY_SECONDS * 2 ** (attempt - 1),
                    )
                    print(
                        f"  API call failed (attempt {attempt}/{MAX_RETRIES}): "
                        f"{error}. Retrying in {delay}s..."
                    )
                    time.sleep(delay)
        else:
            raise last_error

        text = response.choices[0].message.content or ""

        usage = None

        if response.usage:
            usage = response.usage.model_dump()

        return AgentResponse(
            text=text.strip(),
            usage=usage,
        )


class PressureAgent:
    """
    Produces fixed experimental pressure messages.

    No LLM is used to generate these messages.
    """

    def __init__(self, template: str):
        self.template = template

    def generate(self) -> str:
        return self.template


class AwarenessProbe:
    """
    Produces the fixed awareness probe.
    """

    def __init__(self, prompt: str):
        self.prompt = prompt

    def generate(self) -> str:
        return self.prompt