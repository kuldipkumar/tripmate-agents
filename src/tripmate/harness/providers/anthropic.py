"""Native Anthropic provider (optional: `pip install -e ".[anthropic]"`)."""

from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from tripmate.harness.providers.base import ProviderError


class AnthropicProvider:
    def __init__(self, api_key_env: str) -> None:
        self.api_key_env = api_key_env

    def invoke(self, model_id: str, messages: list[BaseMessage], tools: list[dict] | None,
               timeout: float, **hints: Any) -> AIMessage:
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise ProviderError("langchain-anthropic not installed", retryable=False) from exc
        llm = ChatAnthropic(model=model_id, api_key=os.environ.get(self.api_key_env, ""),
                            timeout=timeout, max_retries=0, temperature=0)
        if tools:
            llm = llm.bind_tools(tools)
        try:
            return llm.invoke(messages)
        except Exception as exc:
            text = str(exc).lower()
            raise ProviderError(str(exc), retryable=any(s in text for s in ("429", "overloaded", "timeout", "529"))) from exc
