"""Provider interface: the contract every model backend must meet.

`typing.Protocol` is Python's "structural typing": any class with a matching `invoke` method
counts as a Provider, without inheriting from anything. It's an interface checked by shape
("duck typing" made explicit).

All providers speak LangChain message objects (SystemMessage, HumanMessage, AIMessage,
ToolMessage), the same types LangGraph stores in state, so nothing needs converting.
"""

from __future__ import annotations

from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage


class Provider(Protocol):
    def invoke(self, model_id: str, messages: list[BaseMessage], tools: list[dict] | None,
               timeout: float, **hints: Any) -> AIMessage:
        """Return the model's next message. `tools` uses the OpenAI function-schema format.

        `hints` carries harness metadata (e.g. task profile) that real models ignore but the
        scripted fake uses to behave deterministically.
        """
        ...


class ProviderError(Exception):
    """Raised for failures worth falling back on (rate limit, timeout, 5xx)."""

    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable
