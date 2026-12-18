"""Decision policy: maps (decision, confidence) to a queue band.

This is deterministic and unit-tested — the LLM supplies decision+confidence,
the policy decides where it goes. Consequential status transitions (approved /
rejected) are NOT part of this module; only queue placement happens here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Band:
    status: str | None   # "pending_approval" | "needs_review" | None (no proposal)
    reason: str


def classify(
    decision: str,
    confidence: float,
    *,
    propose_threshold: float = 0.85,
    review_threshold: float = 0.55,
) -> Band:
    """Place a decision in the review queue.

    - match & conf >= propose_threshold -> pending_approval (human fast-lane)
    - match & conf >= review_threshold  -> needs_review (low-confidence match)
    - match & conf <  review_threshold  -> dropped (too weak to bother a human)
    - abstain                           -> needs_review (agent explicitly defers)
    - no_match                          -> dropped (trace still records it)
    """
    confidence = max(0.0, min(1.0, float(confidence)))
    if decision == "match":
        if confidence >= propose_threshold:
            return Band("pending_approval", "high-confidence match (fast lane)")
        if confidence >= review_threshold:
            return Band("needs_review", "low-confidence match routed to human")
        return Band(None, "match confidence below review threshold; not queued")
    if decision == "abstain":
        return Band("needs_review", "agent abstained; human decision required")
    if decision == "no_match":
        return Band(None, "agent rejected pair; trace only")
    raise ValueError(f"unknown decision: {decision!r}")
