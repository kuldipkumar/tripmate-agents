"""OpenAI-compatible provider: one client for Groq, OpenRouter, Gemini, Ollama, vLLM, LM Studio...

Most providers expose the same HTTP API shape as OpenAI (`/chat/completions`), so pointing
LangChain's `ChatOpenAI` at a different `base_url` is all it takes. That's what makes the app
"work with any LLM" (constitution rule 9).

Python concepts used here
-------------------------
* Lazy imports inside a function: the import cost is paid only if this provider is used.
* A small dict cache of client objects keyed by a tuple; tuples are hashable, lists are not.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from tripmate.harness.providers.base import ProviderError


class OpenAICompatProvider:
    def __init__(self, base_url: str, api_key_env: str | None) -> None:
        self.base_url = base_url
        self.api_key_env = api_key_env
        self._clients: dict[tuple, Any] = {}

    def _client(self, model_id: str, timeout: float):
        key = (model_id, timeout)
        if key not in self._clients:
            from langchain_openai import ChatOpenAI  # lazy import

            self._clients[key] = ChatOpenAI(
                model=model_id,
                base_url=self.base_url,
                # Keys come ONLY from the environment. Ollama needs no key, but the client
                # insists on a non-empty string, hence the placeholder.
                api_key=os.environ.get(self.api_key_env, "") if self.api_key_env else "not-needed",
                timeout=timeout,
                max_retries=0,        # retries are the GATEWAY's job, so they are visible and traced
                temperature=0,
            )
        return self._clients[key]

    def invoke(self, model_id: str, messages: list[BaseMessage], tools: list[dict] | None,
               timeout: float, **hints: Any) -> AIMessage:
        llm = self._client(model_id, timeout)
        if tools:
            llm = llm.bind_tools(tools)   # sends the JSON schemas so the model can emit tool_calls
        try:
            return llm.invoke(messages)
        except Exception as exc:  # map SDK-specific errors to one retryable/non-retryable type
            text = str(exc).lower()
            retryable = any(s in text for s in ("429", "rate", "timeout", "timed out", "503", "502", "500", "overloaded"))
            raise ProviderError(f"{type(exc).__name__}: {exc}", retryable=retryable) from exc
