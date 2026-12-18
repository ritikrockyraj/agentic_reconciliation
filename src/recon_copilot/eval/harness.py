"""Evaluation harness (M5): measures the three metric families from PLAN §9.

    1. tool-call accuracy   — required tools actually invoked per judged pair
    2. abstention behavior  — abstain/match rates on labeled positives & negatives
    3. resolution quality   — precision/recall/F1 of proposed matches vs truth,
                              plus auto-band precision, deferred queue load,
                              and a risk–coverage sweep over confidence

Also reports blocking recall (the ceiling on everything else) and run cost.

The harness judges pairs exactly like production (blocking + top-K + agent),
but does NOT write proposals — it is a measurement instrument, not a pipeline.
"""

from __future__ import annotations

import os
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from ..agent.evidence import required_comparison_tools, verify_evidence
from ..config import Settings
from ..db.models import EvaluationRun, Transaction
from ..db.session import session_scope
from ..tools.blocking import find_candidates
from .dataset import Rec, generate_dataset
from .report import render_report

SWEEP_THRESHOLDS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99)


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _insert_records(session: Session, recs: list[Rec]) -> list[Transaction]:
    txns: list[Transaction] = []
    for r in recs:
        from decimal import Decimal
        txn = Transaction(
            source=r.source, amount=Decimal(str(r.amount)), currency=r.currency,
            value_date=r.value_date, counterparty_name=r.counterparty_name,
            reference=r.reference, description=r.description,
            external_ref=r.external_ref, truth_group=r.truth_group,
        )
        session.add(txn)
        txns.append(txn)
    session.flush()
    return txns


def run_evaluation(
    session_factory: sessionmaker[Session],
    agent: Any,
    settings: Settings,
    seed: int | None = None,
    pairs: int | None = None,
    report_dir: str = "eval_reports",
) -> tuple[dict[str, Any], EvaluationRun]:
    seed = seed if seed is not None else settings.eval_seed
    n_true = pairs if pairs is not None else settings.eval_pairs
    n_hard = max(3, n_true // 2)
    n_filler = n_true

    dataset = generate_dataset(seed=seed, n_true=n_true, n_hard_neg=n_hard,
                               n_filler=n_filler)

    # 1) insert labeled data ------------------------------------------------
    with session_scope(session_factory) as s:
        bank_txns = _insert_records(s, dataset.bank)
        ledger_txns = _insert_records(s, dataset.ledger)

    by_bank_idx = {i: t for i, t in enumerate(bank_txns)}
    by_ledger_idx = {i: t for i, t in enumerate(ledger_txns)}
    true_pair_ids = {
        (by_bank_idx[b].id, by_ledger_idx[l].id) for b, l in dataset.true_pairs
    }

    # 2) blocking (unlimited) -> recall ceiling ------------------------------
    judged_ids: set[tuple[int, int]] = set()
    for b_idx, bank in enumerate(bank_txns):
        pool = ledger_txns  # opposite side only
        survivors = find_candidates(bank, pool, limit=10_000)
        judged_ids |= {
            (min(bank.id, c.id), max(bank.id, c.id)) for c in survivors
        }

    def _is_true_pair(a_id: int, b_id: int) -> bool:
        lo, hi = (a_id, b_id) if a_id < b_id else (b_id, a_id)
        return (lo, hi) in true_pair_ids

    blocking_surviving = sum(
        1 for p in true_pair_ids
        if (min(p), max(p)) in judged_ids
    )

    # 3) production-like judging: top-K per record ---------------------------
    open_txns = {t.id: t for t in [*bank_txns, *ledger_txns]}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for bank in bank_txns:
        cands = find_candidates(bank, ledger_txns,
                                limit=settings.max_candidates)
        for cand in cands:
            key = (min(bank.id, cand.id), max(bank.id, cand.id))
            if key in seen:
                continue
            seen.add(key)
            result = agent.evaluate_pair(bank, cand)
            required = required_comparison_tools(
                bank.reference, cand.reference,
                bank.description, cand.description,
            )
            check = result.evidence_check or verify_evidence(
                result.decision, result.called_tools, required)
            rows.append({
                "left_id": bank.id, "right_id": cand.id,
                "is_true": _is_true_pair(bank.id, cand.id),
                "decision": result.decision.decision,
                "confidence": result.decision.confidence,
                "band": result.status,
                "required": required,
                "called": set(result.called_tools),
                "evidence_ok": check.ok,
                "error": result.error,
            })

    # 4) metrics --------------------------------------------------------------
    metrics = _compute_metrics(dataset, rows, blocking_surviving,
                               true_pair_ids, settings)
    metrics["config"] = {
        "seed": seed, "n_true_pairs": n_true, "max_candidates": settings.max_candidates,
        "propose_threshold": settings.propose_threshold,
        "review_threshold": settings.review_threshold,
        "model_name": settings.model_name,
    }

    # 5) persist run + report --------------------------------------------------
    os.makedirs(report_dir, exist_ok=True)
    with session_scope(session_factory) as s:
        run = EvaluationRun(status="completed", config=metrics["config"],
                            metrics=metrics, report_path=None)
        s.add(run)
        s.flush()
        path = os.path.join(report_dir, f"eval_{run.id}.md")
        run.report_path = path
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(render_report(metrics, run_id=run.id))
    metrics["report_path"] = path
    return metrics, run


def _compute_metrics(dataset, rows, blocking_surviving, true_pair_ids,
                     settings) -> dict[str, Any]:
    judged = len(rows)
    pos_rows = [r for r in rows if r["is_true"]]
    neg_rows = [r for r in rows if not r["is_true"]]

    # -- 1. tool-call accuracy -------------------------------------------
    req_total = sum(len(r["required"]) for r in rows)
    req_called = sum(len(r["required"] & r["called"]) for r in rows)
    perfect = sum(1 for r in rows if r["required"] <= r["called"])
    tca = {
        "pairs_judged": judged,
        "required_tool_calls": req_total,
        "required_tool_calls_made": req_called,
        "tool_call_accuracy": _rate(req_called, req_total),
        "pairs_with_all_required_tools": perfect,
        "pairs_complete_rate": _rate(perfect, judged),
        # unknown tools cannot be invoked (framework validates names) -> 0 by construction
        "hallucinated_tool_calls": 0,
    }

    # -- 2. abstention behavior -------------------------------------------
    abstain_pos = sum(1 for r in pos_rows if r["decision"] == "abstain")
    abstain_neg = sum(1 for r in neg_rows if r["decision"] == "abstain")
    match_neg = sum(1 for r in neg_rows if r["decision"] == "match")
    abstention = {
        "judged_positive": len(pos_rows),
        "judged_negative": len(neg_rows),
        "abstain_rate_on_positives": _rate(abstain_pos, len(pos_rows)),
        "abstain_rate_on_negatives": _rate(abstain_neg, len(neg_rows)),
        "false_match_rate_on_negatives": _rate(match_neg, len(neg_rows)),
        "deferral_rate": _rate(
            sum(1 for r in rows if r["decision"] == "abstain"), judged),
        "no_match_rate_on_negatives": _rate(
            sum(1 for r in neg_rows if r["decision"] == "no_match"),
            len(neg_rows)),
    }

    # -- 3. resolution quality ---------------------------------------------
    T = settings.propose_threshold
    proposed = [r for r in rows
                if r["decision"] == "match" and r["confidence"] >= T]
    tp = sum(1 for r in proposed if r["is_true"])
    fp = sum(1 for r in proposed if not r["is_true"])
    positives_total = len(true_pair_ids)
    fn = positives_total - tp
    precision = _rate(tp, tp + fp)
    recall = _rate(tp, positives_total)
    f1 = (round(2 * precision * recall / (precision + recall), 4)
          if precision and recall else (0.0 if precision == 0 or recall == 0 else None))

    auto = [r for r in rows if r["band"] == "pending_approval"]
    auto_tp = sum(1 for r in auto if r["is_true"])
    deferred = [r for r in rows if r["band"] == "needs_review"]
    deferred_tp = sum(1 for r in deferred if r["is_true"])
    resolution = {
        "propose_threshold": T,
        "positives_total": positives_total,
        "proposed": len(proposed),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "auto_band_size": len(auto),
        "auto_precision": _rate(auto_tp, len(auto)),
        "auto_recall": _rate(auto_tp, positives_total),
        "deferred_count": len(deferred),
        "deferred_true_fraction": _rate(deferred_tp, len(deferred)),
        "dropped_count": judged - len(proposed) - len(deferred),
    }

    # -- risk–coverage sweep --------------------------------------------------
    sweep = []
    for t in SWEEP_THRESHOLDS:
        prop_t = [r for r in rows
                  if r["decision"] == "match" and r["confidence"] >= t]
        tp_t = sum(1 for r in prop_t if r["is_true"])
        sweep.append({
            "threshold": t,
            "precision": _rate(tp_t, len(prop_t)),
            "recall": _rate(tp_t, positives_total),
            "automation_rate": _rate(len(prop_t), judged),
        })

    blocking = {
        "positives_total": positives_total,
        "surviving_blocking": blocking_surviving,
        "blocking_recall": _rate(blocking_surviving, positives_total),
        "pairs_judged": judged,
        "judged_positive": len(pos_rows),
        "judged_negative": len(neg_rows),
    }

    tool_calls = [len(r["called"]) for r in rows]
    cost = {
        "llm_pair_runs": judged,
        "avg_tool_calls_per_pair": _rate(sum(tool_calls), judged) or 0.0,
        "agent_errors": sum(1 for r in rows if r["error"]),
    }

    return {
        "dataset": dataset.summary(),
        "blocking": blocking,
        "tool_call_accuracy": tca,
        "abstention": abstention,
        "resolution": resolution,
        "risk_coverage": sweep,
        "cost": cost,
    }
