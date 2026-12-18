"""M5 tests: dataset generator invariants + evaluation harness smoke run."""

from __future__ import annotations

import uuid
from decimal import Decimal

import pytest

from recon_copilot.agent.copilot import PairResult
from recon_copilot.agent.evidence import required_comparison_tools, verify_evidence
from recon_copilot.agent.policy import classify
from recon_copilot.agent.schemas import EvidenceItem, MatchDecision
from recon_copilot.config import Settings
from recon_copilot.db.session import init_db, make_engine, make_session_factory
from recon_copilot.eval.dataset import generate_dataset
from recon_copilot.eval.harness import run_evaluation
from recon_copilot.eval.report import render_report
from recon_copilot.tools.similarity import (
    compare_amount, compare_date, compare_names,
)


# ---------------------------------------------------------- dataset invariants

def test_dataset_shapes_and_labels():
    ds = generate_dataset(seed=5, n_true=8, n_hard_neg=6, n_filler=10)
    assert len(ds.true_pairs) == 8 and len(ds.hard_neg_pairs) == 6
    assert len(ds.bank) == 8 + 6 + 10 and len(ds.ledger) == 8 + 6 + 10

    # true pairs share truth_group; hard negatives do not
    for b, l in ds.true_pairs:
        assert ds.bank[b].truth_group == ds.ledger[l].truth_group
        assert ds.bank[b].source == "bank" and ds.ledger[l].source == "ledger"
    for b, l in ds.hard_neg_pairs:
        assert ds.bank[b].truth_group != ds.ledger[l].truth_group


def test_hard_negative_type_a_same_amount_different_party():
    ds = generate_dataset(seed=5, n_true=4, n_hard_neg=6, n_filler=2)
    b, l = ds.hard_neg_pairs[0]  # even index -> type A
    assert ds.bank[b].amount == ds.ledger[l].amount
    assert ds.bank[b].counterparty_name != ds.ledger[l].counterparty_name


def test_planted_pairs_are_findable_by_deterministic_tools():
    """Perturbations must stay inside the tools' operating envelope."""
    ds = generate_dataset(seed=9, n_true=20, n_hard_neg=4, n_filler=5)
    matched = 0
    for b, l in ds.true_pairs:
        bank, led = ds.bank[b], ds.ledger[l]
        amt = compare_amount.invoke({"amount_a": bank.amount,
                                     "amount_b": led.amount,
                                     "tolerance_rel": 0.01})
        names = compare_names.invoke({"name_a": bank.counterparty_name,
                                      "name_b": led.counterparty_name})
        dates = compare_date.invoke({"date_a": bank.value_date.isoformat(),
                                     "date_b": led.value_date.isoformat()})
        if amt["match"] and names["match"] and dates["match"]:
            matched += 1
    assert matched / len(ds.true_pairs) >= 0.9, f"only {matched} findable"


# ----------------------------------------------------------- judge + harness

class HeuristicJudge:
    """Rule judge implementing the agent interface (no LLM): match only when
    amount (1% tol), name and date all agree — mirrors a well-behaved copilot."""

    def evaluate_pair(self, left, right) -> PairResult:
        run_id = uuid.uuid4().hex
        required = required_comparison_tools(
            left.reference, right.reference, left.description, right.description)
        amt = compare_amount.invoke({"amount_a": float(left.amount),
                                     "amount_b": float(right.amount),
                                     "tolerance_rel": 0.01})
        names = compare_names.invoke({"name_a": left.counterparty_name,
                                      "name_b": right.counterparty_name})
        dates = compare_date.invoke({"date_a": left.value_date.isoformat(),
                                     "date_b": right.value_date.isoformat()})
        agree = amt["match"] and names["match"] and dates["match"]
        decision, conf = ("match", 0.92) if agree else ("abstain", 0.45)
        md = MatchDecision(
            left_id=left.id, right_id=right.id, decision=decision, confidence=conf,
            rationale="all field tools agree" if agree else "field signals disagree",
            evidence=[EvidenceItem(tool=t, score=1.0) for t in required],
        )
        check = verify_evidence(md, called_tools=set(required),
                                required_tools=required)
        return PairResult(run_id=run_id, left_id=left.id, right_id=right.id,
                          decision=md, called_tools=set(required),
                          evidence_check=check,
                          band=classify(decision, conf))


@pytest.fixture()
def eval_env(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/eval.db")
    init_db(engine)
    factory = make_session_factory(engine)
    settings = Settings(_env_file=None, openai_api_key="",
                        eval_seed=3, eval_pairs=8, max_candidates=8)
    return factory, settings


def test_harness_produces_all_metric_families(eval_env, tmp_path):
    factory, settings = eval_env
    metrics, run = run_evaluation(
        factory, HeuristicJudge(), settings, seed=3, pairs=8,
        report_dir=str(tmp_path / "reports"),
    )

    for family in ("dataset", "blocking", "tool_call_accuracy", "abstention",
                   "resolution", "risk_coverage", "cost", "config"):
        assert family in metrics, f"missing metric family {family}"

    # planted pairs must survive blocking (else the ceiling is broken)
    assert metrics["blocking"]["blocking_recall"] == 1.0

    # the heuristic judge always calls every required tool
    assert metrics["tool_call_accuracy"]["tool_call_accuracy"] == 1.0
    assert metrics["tool_call_accuracy"]["hallucinated_tool_calls"] == 0

    # no false matches on labeled negatives for this conservative judge
    fmr = metrics["abstention"]["false_match_rate_on_negatives"]
    assert fmr is None or fmr == 0.0

    res = metrics["resolution"]
    assert 0.0 <= (res["precision"] or 0.0) <= 1.0
    assert res["recall"] is not None and res["recall"] >= 0.5
    assert res["positives_total"] == 8

    # persisted EvaluationRun + markdown report on disk
    assert run.id is not None and run.report_path
    with open(run.report_path, encoding="utf-8") as fh:
        report = fh.read()
    assert "# Evaluation Report" in report and "Tool-call accuracy" in report


def test_report_renders_n_a_for_missing_metrics():
    md = render_report({"dataset": {}, "blocking": {}, "config": {}})
    assert "n/a" in md and md.startswith("# Evaluation Report")
