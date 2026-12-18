"""API tests (M4): full review lifecycle with a stub agent — no LLM, no network."""

from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from recon_copilot.agent.copilot import PairResult
from recon_copilot.agent.evidence import required_comparison_tools, verify_evidence
from recon_copilot.agent.policy import classify
from recon_copilot.agent.schemas import EvidenceItem, MatchDecision
from recon_copilot.api.app import create_app
from recon_copilot.config import Settings
from recon_copilot.db.models import AgentTrace
from recon_copilot.db.session import init_db, make_engine, make_session_factory, session_scope


class StubAgent:
    """Rule-based stand-in for ReconciliationAgent with the same interface.

    match when amounts identical AND normalized names identical, else abstain.
    Persists a couple of trace spans so /traces is testable without an LLM."""

    def __init__(self, session_factory=None):
        self.session_factory = session_factory

    def evaluate_pair(self, left, right) -> PairResult:
        run_id = uuid.uuid4().hex
        if self.session_factory is not None:
            with session_scope(self.session_factory) as s:
                s.add(AgentTrace(run_id=run_id, span_kind="llm", name="chat_model",
                                 inputs={"stub": True}, outputs={"stub": True},
                                 latency_ms=1.0))
        same_amount = float(left.amount) == float(right.amount)
        same_name = left.counterparty_name.upper() == right.counterparty_name.upper()
        required = required_comparison_tools(
            left.reference, right.reference, left.description, right.description)
        if same_amount and same_name:
            decision, conf = "match", 0.93
            rationale = "identical amount and counterparty"
        else:
            decision, conf = "abstain", 0.5
            rationale = "signals differ; deferring to human"
        md = MatchDecision(
            left_id=left.id, right_id=right.id, decision=decision, confidence=conf,
            rationale=rationale,
            evidence=[EvidenceItem(tool=t, score=1.0) for t in required],
        )
        check = verify_evidence(md, called_tools=set(required), required_tools=required)
        band = classify(decision, conf)
        return PairResult(run_id=run_id, left_id=left.id, right_id=right.id,
                          decision=md, called_tools=set(required),
                          evidence_check=check, band=band)


@pytest.fixture()
def client(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/api.db")
    init_db(engine)
    factory = make_session_factory(engine)
    settings = Settings(_env_file=None, openai_api_key="test-key")
    app = create_app(session_factory=factory, agent=StubAgent(factory),
                     settings=settings)
    with TestClient(app) as c:
        yield c


def _mk_record(client, **overrides) -> dict:
    payload = {
        "source": "bank", "amount": 1500.0, "value_date": "2026-03-10",
        "counterparty_name": "Acme Pvt Ltd", "reference": "UTR-112233",
        "description": "invoice 5521",
    }
    payload.update(overrides)
    r = client.post("/records", json=payload)
    assert r.status_code == 201, r.text
    return r.json()


def test_health_reports_llm_config(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["llm_configured"] is True


def test_record_crud_and_validation(client):
    rec = _mk_record(client)
    assert rec["id"] > 0 and rec["source"] == "bank"
    assert client.get(f"/records/{rec['id']}").json()["amount"] == 1500.0
    assert client.get("/records/999999").status_code == 404
    bad = client.post("/records", json={**rec, "amount": -5})
    assert bad.status_code == 422  # pydantic rejects non-positive amount


def test_csv_import_supports_valid_and_invalid_rows(client):
    csv_data = (
        "source,amount,currency,value_date,counterparty_name,reference,description\n"
        "bank,1250.50,INR,2026-12-19,ABC Traders,UPI123,Invoice payment\n"
        "ledger,-10,INR,2026-12-19,XYZ,LEDGER-1,Test\n"
        "ledger,1250.50,INR,2026-12-19,,UPI123,Missing name\n"
    )
    r = client.post(
        "/records/import",
        files={"file": ("records.csv", csv_data.encode("utf-8"), "text/csv")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total_rows"] == 3
    assert body["created"] == 1
    assert body["skipped"] == 2
    assert len(body["errors"]) == 2


def test_reconcile_queues_high_confidence_for_approval(client):
    bank = _mk_record(client, source="bank", counterparty_name="Acme Pvt Ltd",
                      reference="UTR-112233")
    ledger = _mk_record(client, source="ledger", counterparty_name="Acme Pvt Ltd",
                        reference="UTR-112233")

    r = client.post(f"/reconcile/{bank['id']}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["candidates_judged"] == 1
    assert body["queued"] == 1
    pair = body["pairs"][0]
    assert pair["status"] == "pending_approval"
    assert pair["proposal_id"] is not None

    queue = client.get("/review-queue").json()
    assert queue["count"] == 1
    assert queue["bands"] == {"pending_approval": 1}

    # proposal carries deterministic evidence recomputed server-side
    prop = client.get(f"/proposals/{pair['proposal_id']}").json()
    assert prop["evidence"]["tool_results"]["amount"]["score"] == 1.0
    assert prop["evidence"]["composite"]["score"] > 0.8


def test_approve_requires_explicit_confirmation(client):
    bank = _mk_record(client)
    ledger = _mk_record(client, source="ledger")
    pair = client.post(f"/reconcile/{bank['id']}").json()["pairs"][0]
    pid = pair["proposal_id"]

    # missing confirm -> 400, proposal untouched
    r = client.post(f"/proposals/{pid}/approve",
                    json={"actor": "uma", "confirm": False})
    assert r.status_code == 400
    assert client.get(f"/proposals/{pid}").json()["status"] == "pending_approval"

    # missing actor -> 422
    r = client.post(f"/proposals/{pid}/approve", json={"confirm": True})
    assert r.status_code == 422

    # explicit confirmation -> approved + audit row
    r = client.post(f"/proposals/{pid}/approve",
                    json={"actor": "uma", "confirm": True, "note": "checked UTR"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "approved" and body["reviewer"] == "uma"
    assert body["audit_id"] is not None

    audit = client.get("/audit").json()
    assert audit[0]["action"] == "approve" and audit[0]["actor"] == "uma"

    # double-approve -> 409
    r = client.post(f"/proposals/{pid}/approve",
                    json={"actor": "other", "confirm": True})
    assert r.status_code == 409


def test_reject_flow_blocks_later_approval(client):
    bank = _mk_record(client, counterparty_name="Acme")
    ledger = _mk_record(client, source="ledger", counterparty_name="Beta")  # abstain path
    # force a queued proposal via a matching pair instead
    ledger_same = _mk_record(client, source="ledger", counterparty_name="Acme")
    pair = client.post(f"/reconcile/{bank['id']}").json()["pairs"][0]
    pid = pair["proposal_id"]

    r = client.post(f"/proposals/{pid}/reject",
                    json={"actor": "ravi", "reason": "different invoices"})
    assert r.status_code == 200
    assert r.json()["status"] == "rejected"

    # rejected proposals cannot be approved afterwards
    r = client.post(f"/proposals/{pid}/approve",
                    json={"actor": "ravi", "confirm": True})
    assert r.status_code == 409


def test_reconcile_unknown_record_404(client):
    assert client.post("/reconcile/424242").status_code == 404


def test_traces_endpoint_returns_spans(client):
    bank = _mk_record(client, counterparty_name="Acme")
    _mk_record(client, source="ledger", counterparty_name="Acme")
    pair = client.post(f"/reconcile/{bank['id']}").json()["pairs"][0]
    run_id = pair["run_id"]
    r = client.get(f"/traces/{run_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["span_count"] >= 1
    assert body["spans"][0]["run_id"] == run_id
    assert client.get("/traces/nope").status_code == 404
