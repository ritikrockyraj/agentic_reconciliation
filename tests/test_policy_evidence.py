"""Unit tests: decision policy bands + evidence-integrity guardrail (M3)."""

from __future__ import annotations

import pytest

from recon_copilot.agent.evidence import (
    EvidenceCheck,
    required_comparison_tools,
    verify_evidence,
)
from recon_copilot.agent.policy import classify
from recon_copilot.agent.schemas import EvidenceItem, MatchDecision


# ------------------------- policy -------------------------

def test_high_confidence_match_goes_to_fast_lane():
    b = classify("match", 0.92)
    assert b.status == "pending_approval"


def test_low_confidence_match_goes_to_human_review():
    b = classify("match", 0.70)
    assert b.status == "needs_review"


def test_very_low_confidence_match_is_dropped():
    b = classify("match", 0.40)
    assert b.status is None


def test_abstain_always_reaches_human():
    for conf in (0.0, 0.3, 0.6, 0.99):
        assert classify("abstain", conf).status == "needs_review"


def test_no_match_is_never_queued():
    assert classify("no_match", 0.99).status is None


def test_threshold_boundaries_are_inclusive():
    assert classify("match", 0.85).status == "pending_approval"
    assert classify("match", 0.55).status == "needs_review"
    assert classify("match", 0.5499).status is None


def test_unknown_decision_raises():
    with pytest.raises(ValueError):
        classify("merge", 0.9)


# ------------------------- required tools -------------------------

def test_required_tools_always_include_core_three():
    req = required_comparison_tools(None, None, None, None)
    assert req == {"compare_amount", "compare_date", "compare_names"}


def test_required_tools_include_reference_and_description_when_both_present():
    req = required_comparison_tools("UTR-1", "UTR-2", "invoice 5", "invoice 5 payment")
    assert "compare_reference" in req and "compare_description" in req


def test_reference_not_required_when_only_one_side_has_it():
    req = required_comparison_tools("UTR-1", None, None, None)
    assert "compare_reference" not in req


# ------------------------- evidence guardrail -------------------------

def _decision(claimed: list[str]) -> MatchDecision:
    return MatchDecision(
        left_id=1, right_id=2, decision="match", confidence=0.9,
        rationale="amounts and names align per tool scores",
        evidence=[EvidenceItem(tool=t, score=0.9) for t in claimed],
    )


def test_verified_evidence_passes():
    check = verify_evidence(
        _decision(["compare_amount", "compare_date", "compare_names"]),
        called_tools={"compare_amount", "compare_date", "compare_names"},
        required_tools={"compare_amount", "compare_date", "compare_names"},
    )
    assert check.ok and check.reason.startswith("evidence verified")


def test_fabricated_tool_call_is_caught():
    check = verify_evidence(
        _decision(["compare_amount", "compare_reference"]),
        called_tools={"compare_amount", "compare_date", "compare_names"},
        required_tools={"compare_amount", "compare_date", "compare_names"},
    )
    assert not check.ok
    assert "compare_reference" in check.untraced_claimed


def test_unknown_tool_name_is_caught():
    check = verify_evidence(
        _decision(["super_secret_scorer"]),
        called_tools=set(),
        required_tools=set(),
    )
    assert not check.ok and "super_secret_scorer" in check.unknown_claimed


def test_skipping_required_tool_is_caught():
    check = verify_evidence(
        _decision(["compare_amount"]),
        called_tools={"compare_amount"},
        required_tools={"compare_amount", "compare_names", "compare_date"},
    )
    assert not check.ok
    assert "compare_names" in check.missing_required and "compare_date" in check.missing_required
