"""Evidence-integrity guardrail.

The LLM reports which tools it used. We do not trust that claim blindly:

1. every claimed tool must actually appear in the run's trace (no fabricated evidence);
2. every *required* comparison tool for the pair's material fields must have been
   called (no skipping hard fields).

Failure downgrades the proposal to `needs_review` — it never blocks review, it only
prevents a fast-lane approval on unverified evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .schemas import MatchDecision

# Tools the agent may legitimately claim (comparison tools + record reader).
KNOWN_AGENT_TOOLS = frozenset({
    "compare_reference", "compare_amount", "compare_date",
    "compare_names", "compare_description", "get_transaction",
})


def required_comparison_tools(
    reference_a: str | None, reference_b: str | None,
    description_a: str | None, description_b: str | None,
) -> set[str]:
    """Gold set of comparison tools required for a pair, given which material
    fields are present on BOTH sides. amount/date/name are always required."""
    required = {"compare_amount", "compare_date", "compare_names"}
    if (reference_a or "").strip() and (reference_b or "").strip():
        required.add("compare_reference")
    if (description_a or "").strip() and (description_b or "").strip():
        required.add("compare_description")
    return required


@dataclass
class EvidenceCheck:
    ok: bool
    unknown_claimed: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    untraced_claimed: list[str] = field(default_factory=list)
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "unknown_claimed": self.unknown_claimed,
            "missing_required": self.missing_required,
            "untraced_claimed": self.untraced_claimed,
            "reason": self.reason,
        }


def verify_evidence(
    decision: MatchDecision,
    called_tools: Iterable[str],
    required_tools: Iterable[str] | None = None,
) -> EvidenceCheck:
    called = set(called_tools)
    claimed = [e.tool for e in decision.evidence]

    unknown = sorted({t for t in claimed if t not in KNOWN_AGENT_TOOLS})
    # claimed comparison/read tools that were never actually called this run
    untraced = sorted({t for t in claimed if t not in called and t in KNOWN_AGENT_TOOLS})
    missing = sorted(set(required_tools or set()) - called)

    problems = []
    if unknown:
        problems.append(f"claimed unknown tools: {unknown}")
    if untraced:
        problems.append(f"claimed but not in trace: {untraced}")
    if missing:
        problems.append(f"required tools never called: {missing}")

    if problems:
        return EvidenceCheck(ok=False, unknown_claimed=unknown,
                             untraced_claimed=untraced, missing_required=missing,
                             reason="; ".join(problems))
    return EvidenceCheck(ok=True, reason="evidence verified against trace")
