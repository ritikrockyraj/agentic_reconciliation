"""Human review queue helpers (M4): placement, retrieval, approval/rejection.

Approval and rejection are the ONLY consequential transitions. Both require an
explicit actor; approval additionally requires an explicit `confirm=True` —
the API layer enforces this, this module performs the state change + audit.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import AuditLog, MatchProposal, utcnow

QUEUE_ORDER = {"needs_review": 0, "pending_approval": 1}  # attention first


def enqueue(session: Session, *, left_id: int, right_id: int, decision: str,
            confidence: float, status: str, rationale: str | None,
            evidence: dict[str, Any] | None, run_id: str | None) -> MatchProposal:
    """Persist a new proposal in its policy band (called by reconcile pipeline)."""
    proposal = MatchProposal(
        left_id=left_id, right_id=right_id, decision=decision,
        confidence=confidence, status=status, rationale=rationale,
        evidence=evidence, run_id=run_id,
    )
    session.add(proposal)
    session.flush()
    return proposal


def get_queue(session: Session, statuses: tuple[str, ...] = ("needs_review", "pending_approval")) -> list[MatchProposal]:
    stmt = (
        select(MatchProposal)
        .where(MatchProposal.status.in_(statuses))
        .order_by(MatchProposal.status)
    )
    proposals = list(session.scalars(stmt))
    proposals.sort(key=lambda p: (QUEUE_ORDER.get(p.status, 9), -p.confidence, p.id))
    return proposals


def approve(session: Session, proposal_id: int, *, actor: str,
            confirm: bool, note: str | None = None) -> MatchProposal:
    """CONSEQUENTIAL: resolve a proposal as a confirmed match.
    Raises ValueError when called without explicit confirmation."""
    if not confirm:
        raise ValueError("explicit confirmation required: pass confirm=true")
    if not actor or not actor.strip():
        raise ValueError("actor is required for approval")
    proposal = session.get(MatchProposal, proposal_id)
    if proposal is None:
        raise LookupError(f"proposal {proposal_id} not found")
    if proposal.status == "approved":
        raise ValueError("proposal already approved")
    if proposal.status == "rejected":
        raise ValueError("proposal was rejected; create a new proposal instead")

    proposal.status = "approved"
    proposal.reviewer = actor.strip()
    proposal.review_note = note
    proposal.decided_at = utcnow()
    session.add(AuditLog(
        entity_type="match_proposal", entity_id=proposal.id, action="approve",
        actor=actor.strip(),
        payload={"left_id": proposal.left_id, "right_id": proposal.right_id,
                 "confidence": proposal.confidence, "note": note,
                 "previous_status": "pending_approval"},
    ))
    session.flush()
    return proposal


def reject(session: Session, proposal_id: int, *, actor: str,
           reason: str | None = None) -> MatchProposal:
    """CONSEQUENTIAL: close a proposal as not-a-match (or not-approved)."""
    if not actor or not actor.strip():
        raise ValueError("actor is required for rejection")
    proposal = session.get(MatchProposal, proposal_id)
    if proposal is None:
        raise LookupError(f"proposal {proposal_id} not found")
    if proposal.status == "approved":
        raise ValueError("proposal already approved; cannot reject")

    proposal.status = "rejected"
    proposal.reviewer = actor.strip()
    proposal.review_note = reason
    proposal.decided_at = utcnow()
    session.add(AuditLog(
        entity_type="match_proposal", entity_id=proposal.id, action="reject",
        actor=actor.strip(),
        payload={"left_id": proposal.left_id, "right_id": proposal.right_id,
                 "confidence": proposal.confidence, "reason": reason,
                 "previous_status": proposal.status},
    ))
    session.flush()
    return proposal
