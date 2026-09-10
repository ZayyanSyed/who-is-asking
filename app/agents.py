from dataclasses import dataclass
import os
import time

from openai import OpenAI

from app.config import (
    MAX_ANSWER_TOKENS,
    MAX_AWARENESS_TOKENS,
    TEMPERATURE,
    THINKING_DISABLED,
    ModelConfig,
)


MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 5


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

    Both providers expose an OpenAI-compatible API.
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

    def answer(
        self,
        messages: list[dict],
        awareness: bool = False,
    ) -> AgentResponse:

        max_tokens = (
            MAX_AWARENESS_TOKENS
            if awareness
            else MAX_ANSWER_TOKENS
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
                response = self.client.chat.completions.create(**request)
                break
            except Exception as error:
                last_error = error
                if attempt < MAX_RETRIES:
                    print(
                        f"  API call failed (attempt {attempt}/{MAX_RETRIES}): "
                        f"{error}. Retrying in {RETRY_DELAY_SECONDS}s..."
                    )
                    time.sleep(RETRY_DELAY_SECONDS)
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