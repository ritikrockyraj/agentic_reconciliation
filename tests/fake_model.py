"""Scripted chat model for tests: replays a fixed list of AIMessages.

Lets us exercise the REAL create_agent loop (tool execution, structured output
parsing, callbacks) without any network or API key.
"""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class ScriptedToolModel(BaseChatModel):
    """Returns script[0], script[1], ... on successive invocations."""

    script: list[AIMessage] = Field(default_factory=list)
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # noqa: ARG002
        return self  # tool binding is irrelevant: responses are scripted

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: CallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> ChatResult:
        if self.idx >= len(self.script):
            raise RuntimeError(f"script exhausted after {self.idx} responses")
        message = self.script[self.idx]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def ai_tool_calls(calls: list[dict[str, Any]]) -> AIMessage:
    return AIMessage(content="", tool_calls=calls)


def ai_structured(payload: dict[str, Any], call_id: str = "final") -> AIMessage:
    """AIMessage that submits the structured MatchDecision (tool name = class name)."""
    return ai_tool_calls([tool_call("MatchDecision", payload, call_id)])
