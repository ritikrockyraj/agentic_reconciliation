"""The LangChain tool-calling agent (M3).

Flow per candidate pair (see PLAN §7):
  blocking (outside LLM) -> agent invokes comparison tools -> structured
  MatchDecision -> policy band -> evidence guardrail -> PairResult.

The agent has NO database write capability: it reads records through tools and
returns a decision object; persistence happens in the service layer.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from langchain.agents import create_agent
from langchain_core.tools import tool
from sqlalchemy.orm import Session, sessionmaker

from ..config import Settings, get_settings
from ..db.models import Transaction
from ..db.session import session_scope
from ..tools.similarity import COMPARISON_TOOLS
from ..tracing.trace import TraceRecorder
from .evidence import EvidenceCheck, required_comparison_tools, verify_evidence
from .policy import Band, classify
from .prompts import SYSTEM_PROMPT, pair_user_message
from .schemas import MatchDecision


@dataclass
class PairResult:
    """Outcome of judging one candidate pair."""

    run_id: str
    left_id: int
    right_id: int
    decision: MatchDecision
    called_tools: set[str] = field(default_factory=set)
    evidence_check: EvidenceCheck | None = None
    band: Band | None = None
    error: str | None = None

    @property
    def status(self) -> str | None:
        return self.band.status if self.band else None

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "left_id": self.left_id,
            "right_id": self.right_id,
            "decision": self.decision.decision,
            "confidence": self.decision.confidence,
            "rationale": self.decision.rationale,
            "evidence": [e.model_dump() for e in self.decision.evidence],
            "called_tools": sorted(self.called_tools),
            "evidence_check": self.evidence_check.as_dict() if self.evidence_check else None,
            "band": {"status": self.band.status, "reason": self.band.reason} if self.band else None,
            "error": self.error,
        }


def build_agent_tools(session_factory: sessionmaker[Session]) -> list:
    """Agent-facing tools: deterministic comparisons + a read-only record lookup."""

    @tool
    def get_transaction(txn_id: int) -> dict:
        """Fetch the raw fields of one transaction by its integer id. Use to
        re-verify fields you are unsure about before deciding."""
        with session_scope(session_factory) as session:
            txn = session.get(Transaction, int(txn_id))
            return txn.as_dict() if txn else {"error": f"transaction {txn_id} not found"}

    return [*COMPARISON_TOOLS, get_transaction]


class ReconciliationAgent:
    """Wraps a LangChain tool-calling agent with tracing, policy and guardrails."""

    def __init__(self, session_factory: sessionmaker[Session],
                 settings: Settings | None = None, llm=None):
        self.settings = settings or get_settings()
        self.session_factory = session_factory
        # `llm` is injectable for tests (scripted model); production builds ChatOpenAI.
        self.llm = llm if llm is not None else self._build_llm(self.settings)
        self.app = create_agent(
            model=self.llm,
            tools=build_agent_tools(session_factory),
            system_prompt=SYSTEM_PROMPT,
            response_format=MatchDecision,
        )

    @staticmethod
    def _build_llm(settings: Settings):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.model_name,
            api_key=settings.openai_api_key or "not-set",
            base_url=settings.openai_base_url or None,
            temperature=0,
        )

    # ------------------------------------------------------------------ runs
    def evaluate_pair(self, left: Transaction, right: Transaction) -> PairResult:
        """Judge one candidate pair end-to-end. Never raises for agent-level
        failures: errors are captured in the trace and returned on the result."""
        run_id = uuid.uuid4().hex
        recorder = TraceRecorder(run_id, self.session_factory)
        required = required_comparison_tools(
            left.reference, right.reference, left.description, right.description
        )
        try:
            state = self.app.invoke(
                {"messages": [("user", pair_user_message(left, right))]},
                config={"callbacks": [recorder], "metadata": {"recon_run_id": run_id}},
            )
            decision = state.get("structured_response")
            if not isinstance(decision, MatchDecision):
                return PairResult(
                    run_id=run_id, left_id=left.id, right_id=right.id,
                    decision=_fallback_decision(left, right),
                    called_tools=recorder.tools_called,
                    error="Groq/OpenAI-compatible model returned no structured decision",
                    band=Band("needs_review", "agent returned no structured decision; human review required"),
                )
        except Exception as exc:  # noqa: BLE001 - surface agent failures
            return PairResult(
                run_id=run_id, left_id=left.id, right_id=right.id,
                decision=_fallback_decision(left, right),
                called_tools=recorder.tools_called,
                error=f"{type(exc).__name__}: {exc}",
                band=Band("needs_review", "agent run failed; human review required"),
            )

        check = verify_evidence(decision, recorder.tools_called, required)
        band = classify(
            decision.decision, decision.confidence,
            propose_threshold=self.settings.propose_threshold,
            review_threshold=self.settings.review_threshold,
        )
        # Guardrail D7: unverified evidence never reaches the fast lane.
        if not check.ok and band.status == "pending_approval":
            band = Band("needs_review", f"evidence check failed: {check.reason}")

        return PairResult(
            run_id=run_id,
            left_id=decision.left_id or left.id,
            right_id=decision.right_id or right.id,
            decision=decision,
            called_tools=recorder.tools_called,
            evidence_check=check,
            band=band,
        )


def _fallback_decision(left: Transaction, right: Transaction) -> MatchDecision:
    """When the agent itself fails, emit an abstain so the pair reaches humans."""
    return MatchDecision(
        left_id=left.id, right_id=right.id, decision="abstain", confidence=0.0,
        rationale="Agent run failed; defaulting to abstention for human review.",
        evidence=[],
    )
