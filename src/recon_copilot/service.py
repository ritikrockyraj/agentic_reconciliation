"""Reconcile pipeline: blocking -> agent judging -> evidence -> queue placement.

This is the only code path that creates proposals (the LLM cannot write to the
DB; see agent/copilot.py). Deterministic tool scores are recomputed server-side
and stored alongside the agent's claimed evidence so reviewers see verified
numbers, not just the model's word.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .agent.copilot import PairResult, ReconciliationAgent
from .config import Settings, get_settings
from .db.models import MatchProposal, Transaction
from .db.session import session_scope
from .review.queue import enqueue
from .tools.blocking import find_candidates
from .tools.composite import composite_score
from .tools.similarity import (
    compare_amount,
    compare_date,
    compare_description,
    compare_names,
    compare_reference,
)

OPEN_STATUSES = ("needs_review", "pending_approval")


def deterministic_scores(left: Transaction, right: Transaction) -> dict[str, Any]:
    """Re-run the deterministic comparison tools outside the LLM loop."""
    return {
        "amount": compare_amount.invoke({
            "amount_a": float(left.amount), "amount_b": float(right.amount)}),
        "date": compare_date.invoke({
            "date_a": left.value_date.isoformat(), "date_b": right.value_date.isoformat()}),
        "names": compare_names.invoke({
            "name_a": left.counterparty_name, "name_b": right.counterparty_name}),
        "reference": compare_reference.invoke({
            "reference_a": left.reference or "", "reference_b": right.reference or ""}),
        "description": compare_description.invoke({
            "description_a": left.description or "",
            "description_b": right.description or ""}),
    }


def composite_from_tool_results(tool_results: dict[str, Any]) -> dict[str, Any]:
    field_scores = {
        "reference": tool_results["reference"]["score"],
        "amount": tool_results["amount"]["score"],
        "name": tool_results["names"]["score"],
        "date": tool_results["date"]["score"],
        "description": tool_results["description"]["score"],
    }
    return composite_score(field_scores)


@dataclass
class PairOutcome:
    left_id: int
    right_id: int
    run_id: str | None
    decision: str | None
    confidence: float | None
    status: str | None
    reason: str
    proposal_id: int | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "left_id": self.left_id, "right_id": self.right_id,
            "run_id": self.run_id, "decision": self.decision,
            "confidence": self.confidence, "status": self.status,
            "reason": self.reason, "proposal_id": self.proposal_id,
            "error": self.error,
        }


@dataclass
class ReconcileOutcome:
    record_id: int
    candidates_judged: int
    pairs: list[PairOutcome] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "candidates_judged": self.candidates_judged,
            "queued": sum(1 for p in self.pairs if p.proposal_id),
            "pairs": [p.as_dict() for p in self.pairs],
        }


class ReconcileService:
    def __init__(self, session_factory: sessionmaker[Session],
                 agent: ReconciliationAgent, settings: Settings | None = None):
        self.session_factory = session_factory
        self.agent = agent
        self.settings = settings or get_settings()

    def reconcile_record(self, record_id: int) -> ReconcileOutcome:
        with session_scope(self.session_factory) as session:
            record = session.get(Transaction, record_id)
            if record is None:
                raise LookupError(f"transaction {record_id} not found")
            pool = list(session.scalars(
                select(Transaction).where(Transaction.source != record.source)))
            # expire_on_commit=False keeps `record`/`pool` attributes loaded

        candidates = find_candidates(record, pool, limit=self.settings.max_candidates)
        outcome = ReconcileOutcome(record_id=record_id,
                                   candidates_judged=len(candidates))

        for cand in candidates:
            # orientation: bank side is always `left` (PLAN data model)
            left, right = (record, cand) if record.source == "bank" else (cand, record)
            result = self.agent.evaluate_pair(left, right)
            outcome.pairs.append(self._persist(left, right, result))
        return outcome

    # ------------------------------------------------------------------ utils
    def _existing_open_proposal(self, session: Session, left_id: int,
                                right_id: int) -> MatchProposal | None:
        stmt = select(MatchProposal).where(
            MatchProposal.left_id == left_id,
            MatchProposal.right_id == right_id,
            MatchProposal.status.in_(OPEN_STATUSES),
        )
        return session.scalars(stmt).first()

    def _persist(self, left: Transaction, right: Transaction,
                 result: PairResult) -> PairOutcome:
        tool_results = deterministic_scores(left, right)
        evidence: dict[str, Any] = {
            "tool_results": tool_results,
            "composite": composite_from_tool_results(tool_results),
            "agent_claimed": [e.model_dump() for e in result.decision.evidence],
            "evidence_check": result.evidence_check.as_dict()
            if result.evidence_check else None,
            "called_tools": sorted(result.called_tools),
        }
        if result.error:
            evidence["agent_error"] = result.error

        status = result.status  # None => trace-only, nothing queued
        if status is None:
            return PairOutcome(
                left_id=left.id, right_id=right.id, run_id=result.run_id,
                decision=result.decision.decision,
                confidence=result.decision.confidence,
                status=None, reason=result.band.reason if result.band else "",
                error=result.error,
            )

        with session_scope(self.session_factory) as session:
            existing = self._existing_open_proposal(session, left.id, right.id)
            if existing:
                return PairOutcome(
                    left_id=left.id, right_id=right.id, run_id=result.run_id,
                    decision=result.decision.decision,
                    confidence=result.decision.confidence,
                    status=existing.status,
                    reason="existing open proposal reused (no duplicate)",
                    proposal_id=existing.id, error=result.error,
                )
            proposal = enqueue(
                session,
                left_id=left.id, right_id=right.id,
                decision=result.decision.decision,
                confidence=result.decision.confidence,
                status=status,
                rationale=result.decision.rationale,
                evidence=evidence,
                run_id=result.run_id,
            )
            proposal_id = proposal.id

        return PairOutcome(
            left_id=left.id, right_id=right.id, run_id=result.run_id,
            decision=result.decision.decision,
            confidence=result.decision.confidence,
            status=status, reason=result.band.reason if result.band else "",
            proposal_id=proposal_id, error=result.error,
        )
