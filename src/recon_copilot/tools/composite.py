"""Explainable weighted composite score over field-level similarity scores.

Used for: (a) an evidence breakdown the reviewer sees, (b) the eval baseline.
The LLM is free to reason over individual tool scores; this is the deterministic
summary of them.
"""

from __future__ import annotations

from typing import Any

DEFAULT_WEIGHTS: dict[str, float] = {
    "reference": 0.30,
    "amount": 0.25,
    "name": 0.20,
    "date": 0.15,
    "description": 0.10,
}


def composite_score(
    field_scores: dict[str, float | None],
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Weighted average over fields present (non-None) in `field_scores`.
    Weights are renormalized over present fields so missing fields never tank
    the score — but the breakdown records exactly what was (not) used."""
    w = dict(weights or DEFAULT_WEIGHTS)
    present = {k: float(v) for k, v in field_scores.items() if v is not None and k in w}
    if not present:
        return {"score": 0.0, "breakdown": {}, "used_fields": [], "missing_fields": list(field_scores)}
    total_w = sum(w[k] for k in present)
    overall = sum(w[k] * present[k] for k in present) / total_w
    breakdown = {
        k: {
            "score": round(present[k], 4),
            "weight": round(w[k] / total_w, 4),
            "contribution": round(w[k] / total_w * present[k], 4),
        }
        for k in sorted(present, key=lambda k: -w[k])
    }
    missing = [k for k in field_scores if k not in present]
    return {
        "score": round(overall, 4),
        "breakdown": breakdown,
        "used_fields": sorted(present),
        "missing_fields": missing,
    }
