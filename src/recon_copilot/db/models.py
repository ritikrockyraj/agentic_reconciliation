"""SQLAlchemy models (portable across SQLite dev and PostgreSQL production)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """Naive UTC timestamp (stored consistently on SQLite and Postgres)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    """One reconciled record from either source side."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(16))  # "bank" | "ledger"
    external_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    amount: Mapped[Decimal] = mapped_column(Numeric(18, 2))
    currency: Mapped[str] = mapped_column(String(8), default="INR")
    value_date: Mapped[date] = mapped_column(Date)
    counterparty_name: Mapped[str] = mapped_column(String(255))
    reference: Mapped[str | None] = mapped_column(String(128), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Synthetic ground-truth cluster id; NULL for real/unknown data.
    truth_group: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    __table_args__ = (Index("ix_tx_source_date", "source", "value_date"),)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "external_ref": self.external_ref,
            "amount": float(self.amount),
            "currency": self.currency,
            "value_date": self.value_date.isoformat(),
            "counterparty_name": self.counterparty_name,
            "reference": self.reference,
            "description": self.description,
            "truth_group": self.truth_group,
        }


# Proposal lifecycle: needs_review | pending_approval | approved | rejected
PROPOSAL_STATUSES = ("needs_review", "pending_approval", "approved", "rejected")
DECISIONS = ("match", "no_match", "abstain")


class MatchProposal(Base):
    """Agent proposal for one candidate pair. Never written by the LLM directly —
    only by the reconcile pipeline; status transitions to approved/rejected only
    through the human review endpoints."""

    __tablename__ = "match_proposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    left_id: Mapped[int] = mapped_column(ForeignKey("transactions.id"))
    right_id: Mapped[int] = mapped_column(ForeignKey("transactions.id"))
    decision: Mapped[str] = mapped_column(String(16))  # match | no_match | abstain
    confidence: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(24), index=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    reviewer: Mapped[str | None] = mapped_column(String(128), nullable=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    left = relationship("Transaction", foreign_keys=[left_id])
    right = relationship("Transaction", foreign_keys=[right_id])

    __table_args__ = (Index("ix_prop_pair", "left_id", "right_id"),)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "left_id": self.left_id,
            "right_id": self.right_id,
            "decision": self.decision,
            "confidence": round(self.confidence, 4),
            "status": self.status,
            "rationale": self.rationale,
            "evidence": self.evidence,
            "run_id": self.run_id,
            "reviewer": self.reviewer,
            "review_note": self.review_note,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "decided_at": self.decided_at.isoformat() if self.decided_at else None,
        }


class AgentTrace(Base):
    """One span of an agent run (llm | tool | chain)."""

    __tablename__ = "agent_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    parent_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    span_kind: Mapped[str] = mapped_column(String(16))  # llm | tool | chain
    name: Mapped[str] = mapped_column(String(128))
    inputs: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    outputs: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    tokens_in: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_out: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
            "span_kind": self.span_kind,
            "name": self.name,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class EvaluationRun(Base):
    """Metrics snapshot of one evaluation-harness execution."""

    __tablename__ = "evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    status: Mapped[str] = mapped_column(String(16), default="completed")
    config: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    report_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "status": self.status,
            "config": self.config,
            "metrics": self.metrics,
            "report_path": self.report_path,
        }


class AuditLog(Base):
    """Immutable record of consequential actions (approve/reject)."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(32))  # "match_proposal"
    entity_id: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(32))  # approve | reject
    actor: Mapped[str] = mapped_column(String(128))
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "action": self.action,
            "actor": self.actor,
            "payload": self.payload,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
