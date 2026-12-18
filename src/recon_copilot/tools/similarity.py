"""Deterministic similarity tools.

Every tool is a pure function: same inputs -> same outputs, no network, no clock,
no randomness. The LLM *chooses* which tools to call and interprets their results;
it never computes similarity itself. Each result carries:

    tool, score (0..1), match (boolean at tool-specific threshold), method, detail
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from langchain_core.tools import tool
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

# --------------------------------------------------------------------------
# helpers (pure)
# --------------------------------------------------------------------------

_REF_STRIP = re.compile(r"[^A-Z0-9]")
_WORD_STRIP = re.compile(r"[^A-Z0-9 ]")

# Common reference noise: bank prefixes / channel tags that differ across systems.
_REF_PREFIXES = (
    "UTR",
    "NEFT",
    "IMPS",
    "RTGS",
    "TXN",
    "REF",
    "PAYMENTID",
    "PMT",
)


def normalize_ref(value: str | None) -> str:
    """Uppercase, drop punctuation; strip leading channel prefixes (idempotent)."""
    if not value:
        return ""
    s = _REF_STRIP.sub("", value.upper())
    for prefix in _REF_PREFIXES:
        if s.startswith(prefix) and len(s) > len(prefix) + 4:
            s = s[len(prefix) :]
    return s


def normalize_name(value: str | None) -> str:
    """Uppercase, collapse punctuation/space, sort tokens (order-insensitive)."""
    if not value:
        return ""
    s = _WORD_STRIP.sub(" ", value.upper())
    tokens = sorted(t for t in s.split() if t)
    return " ".join(tokens)


def _result(tool_name: str, score: float, match: bool, method: str, detail: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool": tool_name,
        "score": round(float(score), 4),
        "match": bool(match),
        "method": method,
        "detail": detail,
    }


def _parse_date(value: str) -> date:
    value = value.strip()
    if not value:
        raise ValueError("empty date")
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return datetime.strptime(value[:10], "%d/%m/%Y").date()


# --------------------------------------------------------------------------
# comparison tools (LangChain @tool — the agent-facing surface)
# --------------------------------------------------------------------------


@tool
def compare_reference(reference_a: str, reference_b: str) -> dict[str, Any]:
    """Compare two transaction reference / UTR / payment ids after normalization
    (case, punctuation, and channel prefixes like UTR/NEFT/IMPS removed).
    Use whenever both records carry a reference number. Returns score 0..1 and match."""
    na, nb = normalize_ref(reference_a), normalize_ref(reference_b)
    if not na or not nb:
        return _result(
            "compare_reference", 0.0, False, "missing",
            {"normalized_a": na, "normalized_b": nb, "reason": "one or both references empty"},
        )
    if na == nb:
        return _result("compare_reference", 1.0, True, "exact-normalized",
                       {"normalized_a": na, "normalized_b": nb})
    ratio = fuzz.ratio(na, nb) / 100.0
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    contained = len(shorter) >= 6 and shorter in longer
    score = max(ratio, 0.95) if contained else ratio
    return _result(
        "compare_reference", score, score >= 0.90,
        "containment" if contained else "fuzzy-ratio",
        {"normalized_a": na, "normalized_b": nb, "ratio": round(ratio, 4), "contained": contained},
    )


@tool
def compare_amount(amount_a: float, amount_b: float, tolerance_abs: float = 0.01,
                   tolerance_rel: float = 0.0) -> dict[str, Any]:
    """Compare two transaction amounts (same currency). Default tolerance is 0.01
    absolute; pass tolerance_rel (e.g. 0.01 = 1%) for fee-adjusted comparisons.
    Returns score 0..1 (graded closeness) and match (within tolerance)."""
    a, b = float(amount_a), float(amount_b)
    diff = abs(a - b)
    scale = max(abs(a), abs(b))
    allowed = max(tolerance_abs, tolerance_rel * scale)
    horizon = max(scale * 0.01, tolerance_abs)  # materiality horizon for grading
    score = 1.0 if diff == 0.0 else max(0.0, 1.0 - diff / horizon) if horizon > 0 else 0.0
    return _result(
        "compare_amount", score, diff <= allowed,
        "abs/rel tolerance",
        {"amount_a": a, "amount_b": b, "abs_diff": round(diff, 4),
         "allowed": round(allowed, 4), "within_tolerance": diff <= allowed},
    )


@tool
def compare_date(date_a: str, date_b: str, max_days: int = 3) -> dict[str, Any]:
    """Compare two value dates (ISO 'YYYY-MM-DD'). match = within max_days
    (default 3) — covers weekend/holiday shifts. Score decays linearly to 0 at 14 days."""
    try:
        da, db = _parse_date(date_a), _parse_date(date_b)
    except ValueError as exc:
        return _result("compare_date", 0.0, False, "parse-error", {"error": str(exc)})
    days = abs((da - db).days)
    score = max(0.0, 1.0 - days / 14.0)
    return _result(
        "compare_date", score, days <= max_days, "day-delta",
        {"date_a": da.isoformat(), "date_b": db.isoformat(), "days_apart": days,
         "max_days": max_days},
    )


@tool
def compare_names(name_a: str, name_b: str) -> dict[str, Any]:
    """Compare two counterparty names (order-insensitive, typo-tolerant).
    Combines token-sort fuzzy ratio with Jaro-Winkler. Use for payer/payee names.
    Returns score 0..1 and match (score >= 0.85)."""
    a, b = (name_a or "").strip(), (name_b or "").strip()
    if not a or not b:
        return _result("compare_names", 0.0, False, "missing",
                       {"reason": "one or both names empty"})
    na, nb = normalize_name(a), normalize_name(b)
    # uppercase before token-sort so case changes never sink the score
    token_sort = fuzz.token_sort_ratio(a.upper(), b.upper()) / 100.0
    jw = JaroWinkler.similarity(na, nb)
    score = 0.5 * token_sort + 0.5 * jw
    return _result(
        "compare_names", score, score >= 0.85, "token-sort+jaro-winkler",
        {"name_a": a, "name_b": b, "token_sort": round(token_sort, 4),
         "jaro_winkler": round(jw, 4)},
    )


@tool
def compare_description(description_a: str, description_b: str) -> dict[str, Any]:
    """Compare two free-text descriptions/narrations (token-set overlap, so extra
    words like 'invoice' or 'part payment' do not sink the score).
    Returns score 0..1 and match (score >= 0.80)."""
    a, b = (description_a or "").strip(), (description_b or "").strip()
    if not a or not b:
        return _result("compare_description", 0.0, False, "missing",
                       {"reason": "one or both descriptions empty"})
    score = fuzz.token_set_ratio(a, b) / 100.0
    return _result(
        "compare_description", score, score >= 0.80, "token-set-ratio",
        {"description_a": a[:120], "description_b": b[:120]},
    )


COMPARISON_TOOLS = [
    compare_reference,
    compare_amount,
    compare_date,
    compare_names,
    compare_description,
]

TOOL_BY_NAME = {t.name: t for t in COMPARISON_TOOLS}
