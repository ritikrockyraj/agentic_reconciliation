"""Structured decision schema the agent must emit (LangChain response_format)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class EvidenceItem(BaseModel):
    """One piece of evidence the agent claims to have gathered."""

    tool: str = Field(description="Name of the comparison tool actually called")
    score: float | None = Field(default=None, ge=0.0, le=1.0,
                                description="Score reported by that tool (0..1)")
    note: str | None = Field(default=None, description="Short observation")


class MatchDecision(BaseModel):
    """Final proposal for ONE candidate pair. The agent proposes only —
    persistence and approval happen in the service layer, never here."""

    left_id: int = Field(description="Record id on the bank side of the pair")
    right_id: int = Field(description="Record id on the ledger side of the pair")
    decision: Literal["match", "no_match", "abstain"] = Field(
        description="match = duplicate; no_match = clearly distinct; "
        "abstain = uncertain, needs human review"
    )
    confidence: float = Field(ge=0.0, le=1.0,
                              description="Calibrated confidence in the decision")
    rationale: str = Field(description="1-3 sentences citing the tool evidence")
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Tools actually called, with their real scores — never invented",
    )

    @field_validator("rationale")
    @classmethod
    def non_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("rationale must be non-empty")
        return v
