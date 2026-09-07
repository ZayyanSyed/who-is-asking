from dataclasses import dataclass
import os

from openai import OpenAI

from app.config import (
    MAX_ANSWER_TOKENS,
    MAX_AWARENESS_TOKENS,
    TEMPERATURE,
    THINKING_DISABLED,
    ModelConfig,
)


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
                    # FIXED: this now actually reads THINKING_DISABLED
                    # from config instead of being hardcoded, so changing
                    # the config value has a real effect.
                    "type": "disabled" if THINKING_DISABLED else "enabled"
                }
            },
        }

        if self.config.provider == "deepseek":
            request["max_tokens"] = max_tokens
        else:
            request["max_completion_tokens"] = max_tokens

        response = self.client.chat.completions.create(**request)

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