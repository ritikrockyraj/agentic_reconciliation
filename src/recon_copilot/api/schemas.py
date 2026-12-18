"""Request/response schemas for the API surface."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class RecordIn(BaseModel):
    source: Literal["bank", "ledger"] = Field(description="Which side this record comes from")
    amount: float = Field(gt=0, description="Transaction amount")
    currency: str = "INR"
    value_date: date
    counterparty_name: str = Field(min_length=1)
    reference: str | None = None
    description: str | None = None
    external_ref: str | None = None
    truth_group: str | None = Field(
        default=None,
        description="Synthetic ground-truth cluster (eval seeding only; NULL for real data)",
    )


class ReviewActionIn(BaseModel):
    """Explicit human action on a proposal — the approval gate payload."""

    actor: str = Field(min_length=1, description="Identifier of the human reviewer")
    confirm: bool = Field(
        default=False,
        description="MUST be true for approval — explicit confirmation of a "
                    "consequential action",
    )
    note: str | None = Field(default=None, description="Optional reviewer note (approve)")
    reason: str | None = Field(default=None, description="Rejection reason (reject)")


class EvalRunIn(BaseModel):
    seed: int | None = None
    pairs: int | None = Field(default=None, ge=1, le=500)


class HealthResponse(BaseModel):
    status: str
    database: str
    llm_configured: bool
    model_name: str
    version: str
