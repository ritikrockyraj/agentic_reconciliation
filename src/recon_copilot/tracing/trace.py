"""LangChain callback handler that persists every span of an agent run to
`agent_traces` (G5): llm calls, tool calls, chain steps, latency, tokens, errors.

One TraceRecorder instance = one top-level run (one candidate pair judged).
The public `run_id` we generate is stamped on every span; LangChain's own
run/parent ids are preserved in `parent_run_id` for hierarchy reconstruction.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from sqlalchemy.orm import Session, sessionmaker

from ..db.models import AgentTrace
from ..db.session import session_scope


def jsonable(obj: Any) -> Any:
    """Best-effort JSON-safe conversion for trace payloads."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, BaseMessage):
        return {"role": obj.type, "content": str(obj.content)[:4000]}
    if hasattr(obj, "model_dump"):
        try:
            return jsonable(obj.model_dump())
        except Exception:  # pragma: no cover - defensive
            pass
    if isinstance(obj, BaseException):
        return f"{type(obj).__name__}: {obj}"
    return str(obj)[:4000]


def _content_to_json(content: Any) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except (ValueError, TypeError):
            return content
    return jsonable(content)


class TraceRecorder(BaseCallbackHandler):
    """Writes spans eagerly (one DB transaction per event) so traces survive
    crashes mid-run. Thread-safe via an internal lock."""

    def __init__(self, run_id: str, session_factory: sessionmaker[Session]):
        super().__init__()
        self.run_id = run_id
        self._factory = session_factory
        self._lock = threading.Lock()
        self._t0: dict[Any, float] = {}
        self._tool_names: set[str] = set()
        self._llm_calls = 0
        self._tool_calls = 0

    # -- introspection for the evidence guardrail / eval --------------------
    @property
    def tools_called(self) -> set[str]:
        with self._lock:
            return set(self._tool_names)

    @property
    def counts(self) -> dict[str, int]:
        with self._lock:
            return {"llm": self._llm_calls, "tool": self._tool_calls,
                    "tools": sorted(self._tool_names)}

    # -- internals ------------------------------------------------------------
    def _insert(self, *, span_kind: str, name: str, inputs: Any = None,
                outputs: Any = None, error: str | None = None,
                parent_run_id: Any = None, latency_ms: float | None = None,
                tokens_in: int | None = None, tokens_out: int | None = None) -> None:
        row = AgentTrace(
            run_id=self.run_id,
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            span_kind=span_kind,
            name=str(name)[:128],
            inputs=jsonable(inputs),
            outputs=jsonable(outputs),
            error=error,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
        try:
            with session_scope(self._factory) as session:
                session.add(row)
        except Exception:
            # Tracing must never take down the agent run.
            pass

    def _start(self, run_id: Any) -> float:
        with self._lock:
            self._t0[run_id] = time.perf_counter()
            return self._t0[run_id]

    def _elapsed_ms(self, run_id: Any) -> float | None:
        with self._lock:
            t0 = self._t0.pop(run_id, None)
        return round((time.perf_counter() - t0) * 1000, 2) if t0 else None

    # -- LLM -------------------------------------------------------------------
    def on_llm_start(self, serialized: Any, prompts: list[str], *, run_id: Any,
                     parent_run_id: Any = None, **kwargs: Any) -> None:
        self._start(run_id)
        with self._lock:
            self._llm_calls += 1
        self._insert(span_kind="llm", name=kwargs.get("name") or "chat_model",
                     inputs={"prompts": [p[:2000] for p in prompts]},
                     parent_run_id=parent_run_id)

    def on_llm_end(self, response: LLMResult, *, run_id: Any,
                   parent_run_id: Any = None, **kwargs: Any) -> None:
        latency = self._elapsed_ms(run_id)
        usage: dict[str, Any] = {}
        try:
            usage = response.llm_output.get("usage", {}) if response.llm_output else {}
            if not usage and response.generations:
                meta = getattr(response.generations[0][0].message, "usage_metadata", None)
                if meta:
                    usage = meta
        except Exception:  # pragma: no cover - defensive
            usage = {}
        self._insert(span_kind="llm", name=kwargs.get("name") or "chat_model",
                     outputs={"generations": jsonable(response.generations)[:3]},
                     parent_run_id=parent_run_id, latency_ms=latency,
                     tokens_in=usage.get("input_tokens") or usage.get("prompt_tokens"),
                     tokens_out=usage.get("output_tokens") or usage.get("completion_tokens"))

    def on_llm_error(self, error: BaseException, *, run_id: Any,
                     parent_run_id: Any = None, **kwargs: Any) -> None:
        latency = self._elapsed_ms(run_id)
        self._insert(span_kind="llm", name=kwargs.get("name") or "chat_model",
                     error=jsonable(error), parent_run_id=parent_run_id,
                     latency_ms=latency)

    # -- tools ------------------------------------------------------------------
    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: Any,
                      parent_run_id: Any = None, **kwargs: Any) -> None:
        self._start(run_id)
        with self._lock:
            self._tool_calls += 1
        name = (serialized or {}).get("name") if isinstance(serialized, dict) else None
        name = kwargs.get("name") or name or "tool"
        with self._lock:
            self._tool_names.add(str(name))
        raw_inputs = kwargs.get("inputs")
        self._insert(span_kind="tool", name=str(name),
                     inputs=_content_to_json(raw_inputs) if raw_inputs is not None
                     else {"input": input_str[:2000]},
                     parent_run_id=parent_run_id)

    def on_tool_end(self, output: Any, *, run_id: Any, parent_run_id: Any = None,
                    **kwargs: Any) -> None:
        latency = self._elapsed_ms(run_id)
        name = kwargs.get("name") or "tool"
        self._insert(span_kind="tool", name=str(name),
                     outputs=_content_to_json(output), parent_run_id=parent_run_id,
                     latency_ms=latency)

    def on_tool_error(self, error: BaseException, *, run_id: Any,
                      parent_run_id: Any = None, **kwargs: Any) -> None:
        latency = self._elapsed_ms(run_id)
        name = kwargs.get("name") or "tool"
        self._insert(span_kind="tool", name=str(name), error=jsonable(error),
                     parent_run_id=parent_run_id, latency_ms=latency)

    # -- chains / graph nodes -----------------------------------------------------
    def on_chain_start(self, serialized: Any, inputs: dict[str, Any], *, run_id: Any,
                       parent_run_id: Any = None, **kwargs: Any) -> None:
        self._start(run_id)
        name = kwargs.get("name") or (serialized or {}).get("name") if isinstance(serialized, dict) else None
        name = name or kwargs.get("run_type") or "chain"
        self._insert(span_kind="chain", name=str(name),
                     inputs={"keys": list(inputs)} if isinstance(inputs, dict) else inputs,
                     parent_run_id=parent_run_id)

    def on_chain_end(self, outputs: Any, *, run_id: Any, parent_run_id: Any = None,
                     **kwargs: Any) -> None:
        latency = self._elapsed_ms(run_id)
        name = kwargs.get("name") or "chain"
        self._insert(span_kind="chain", name=str(name),
                     outputs=outputs if isinstance(outputs, dict) else {"output": jsonable(outputs)},
                     parent_run_id=parent_run_id, latency_ms=latency)

    def on_chain_error(self, error: BaseException, *, run_id: Any,
                       parent_run_id: Any = None, **kwargs: Any) -> None:
        latency = self._elapsed_ms(run_id)
        name = kwargs.get("name") or "chain"
        self._insert(span_kind="chain", name=str(name), error=jsonable(error),
                     parent_run_id=parent_run_id, latency_ms=latency)
