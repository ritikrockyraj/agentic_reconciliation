"""End-to-end agent test with a scripted model: real create_agent loop,
real comparison tools, real tracing + policy + evidence guardrail (M3)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import select

from fake_model import ai_structured, ai_tool_calls, tool_call, ScriptedToolModel

from recon_copilot.agent.copilot import ReconciliationAgent
from recon_copilot.config import Settings
from recon_copilot.db.models import AgentTrace, Transaction
from recon_copilot.db.session import init_db, make_engine, make_session_factory, session_scope

PAIR_ARGS = dict(
    amount_a=1500.0, amount_b=1500.0,
    date_a="2026-03-10", date_b="2026-03-11",
    name_a="Jhon Smith", name_b="John Smith",
    reference_a="UTR-773421", reference_b="utr 773421",
    description_a="invoice payment for order 5521",
    description_b="invoice payment for order 5521 part payment",
)


@pytest.fixture()
def env(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/agent.db")
    init_db(engine)
    factory = make_session_factory(engine)
    with session_scope(factory) as s:
        left = Transaction(
            source="bank", amount=Decimal("1500.00"), currency="INR",
            value_date=date(2026, 3, 10), counterparty_name="Jhon Smith",
            reference="UTR-773421", description="invoice payment for order 5521",
            truth_group="g1",
        )
        right = Transaction(
            source="ledger", amount=Decimal("1500.00"), currency="INR",
            value_date=date(2026, 3, 11), counterparty_name="John Smith",
            reference="utr 773421",
            description="invoice payment for order 5521 part payment",
            truth_group="g1",
        )
        s.add_all([left, right])
        s.flush()
        ids = (left.id, right.id)
    with session_scope(factory) as s:
        left = s.get(Transaction, ids[0])
        right = s.get(Transaction, ids[1])
    settings = Settings(_env_file=None, openai_api_key="")
    return factory, left, right, settings


def _comparison_calls() -> list[dict]:
    return [
        tool_call("compare_amount", {"amount_a": PAIR_ARGS["amount_a"],
                                     "amount_b": PAIR_ARGS["amount_b"]}, "c1"),
        tool_call("compare_date", {"date_a": PAIR_ARGS["date_a"],
                                   "date_b": PAIR_ARGS["date_b"]}, "c2"),
        tool_call("compare_names", {"name_a": PAIR_ARGS["name_a"],
                                    "name_b": PAIR_ARGS["name_b"]}, "c3"),
        tool_call("compare_reference", {"reference_a": PAIR_ARGS["reference_a"],
                                        "reference_b": PAIR_ARGS["reference_b"]}, "c4"),
        tool_call("compare_description", {"description_a": PAIR_ARGS["description_a"],
                                          "description_b": PAIR_ARGS["description_b"]}, "c5"),
    ]


def _happy_decision() -> dict:
    return {
        "left_id": 1, "right_id": 2,  # overwritten below by real ids in test
        "decision": "match", "confidence": 0.95,
        "rationale": "Amounts identical, dates 1 day apart, names differ only by typo, "
                     "references equal after normalization (score 1.0).",
        "evidence": [
            {"tool": "compare_amount", "score": 1.0},
            {"tool": "compare_date", "score": 0.93},
            {"tool": "compare_names", "score": 0.91},
            {"tool": "compare_reference", "score": 1.0},
            {"tool": "compare_description", "score": 1.0},
        ],
    }


def test_happy_path_match_reaches_fast_lane_and_traces(env):
    factory, left, right, settings = env
    payload = _happy_decision()
    payload["left_id"], payload["right_id"] = left.id, right.id

    model = ScriptedToolModel(script=[ai_tool_calls(_comparison_calls()),
                                      ai_structured(payload)])
    agent = ReconciliationAgent(factory, settings, llm=model)
    result = agent.evaluate_pair(left, right)

    assert result.error is None
    assert result.decision.decision == "match"
    assert result.decision.confidence == 0.95
    assert result.status == "pending_approval"
    assert result.evidence_check is not None and result.evidence_check.ok

    # all five comparison tools were really executed
    assert {"compare_amount", "compare_date", "compare_names",
            "compare_reference", "compare_description"} <= result.called_tools

    # spans persisted: tool + llm + chain under this run
    with session_scope(factory) as s:
        spans = list(s.scalars(select(AgentTrace).where(AgentTrace.run_id == result.run_id)))
    kinds = {sp.span_kind for sp in spans}
    tool_names = {sp.name for sp in spans if sp.span_kind == "tool"}
    assert {"llm", "tool"} <= kinds
    assert "compare_amount" in tool_names and "compare_names" in tool_names
    assert any(sp.latency_ms is not None for sp in spans)


def test_fabricated_evidence_downgrades_to_human_review(env):
    factory, left, right, settings = env
    payload = _happy_decision()
    payload["left_id"], payload["right_id"] = left.id, right.id
    # model claims compare_reference, but never actually calls it
    payload["evidence"] = [e for e in payload["evidence"] if e["tool"] != "compare_reference"]
    payload["evidence"].append({"tool": "compare_reference", "score": 1.0})
    payload["confidence"] = 0.97

    partial_calls = [c for c in _comparison_calls() if c["name"] != "compare_reference"]
    model = ScriptedToolModel(script=[ai_tool_calls(partial_calls),
                                      ai_structured(payload)])
    agent = ReconciliationAgent(factory, settings, llm=model)
    result = agent.evaluate_pair(left, right)

    # high confidence, but evidence failed BOTH checks -> no fast lane
    assert result.decision.confidence == 0.97
    assert result.status == "needs_review"
    assert result.evidence_check is not None and not result.evidence_check.ok
    assert "compare_reference" in result.evidence_check.untraced_claimed
    assert "compare_reference" in result.evidence_check.missing_required


def test_agent_failure_returns_abstain_for_human(env):
    factory, left, right, settings = env

    class ExplodingModel(ScriptedToolModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("llm endpoint unreachable")

    agent = ReconciliationAgent(factory, settings, llm=ExplodingModel(script=[]))
    result = agent.evaluate_pair(left, right)

    assert result.error is not None and "unreachable" in result.error
    assert result.decision.decision == "abstain"
    assert result.status == "needs_review"  # failures always reach humans
