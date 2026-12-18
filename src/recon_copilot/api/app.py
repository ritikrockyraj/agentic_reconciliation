"""FastAPI application (M4).

Wiring: create_app(session_factory?, agent?, settings?) lets tests inject a
SQLite DB and a stub agent; production uses DATABASE_URL + the real LLM agent.

Route groups (PLAN §10): records · reconcile · proposals/review · traces · eval.
"""

from __future__ import annotations

import csv
import io
import os
from decimal import Decimal, InvalidOperation
from typing import Any
from pydantic import ValidationError

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from sqlalchemy import func, select, text

from .. import __version__
from ..agent.copilot import ReconciliationAgent
from ..config import Settings, get_settings
from ..db.models import AgentTrace, AuditLog, EvaluationRun, MatchProposal, Transaction
from ..db.session import init_db, make_engine, make_session_factory, session_scope
from ..review.queue import approve as queue_approve
from ..review.queue import get_queue, reject as queue_reject
from ..service import ReconcileService
from .schemas import EvalRunIn, HealthResponse, RecordIn, ReviewActionIn


def create_app(
    session_factory=None,
    agent=None,
    settings: Settings | None = None,
    service: ReconcileService | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    if session_factory is None:
        url = settings.database_url
        if url.startswith("sqlite:///"):
            path = url.removeprefix("sqlite:///")
            if path and path != ":memory:":
                os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        engine = make_engine(url)
        init_db(engine)
        session_factory = make_session_factory(engine)
        with session_scope(session_factory) as s:
            record_count = s.scalar(select(func.count()).select_from(Transaction))
        if record_count == 0:
            from ..seed import seed
            seed(
                seed_val=settings.eval_seed,
                n_true=30,
                n_hard=20,
                n_filler=50,
                database_url=url,
            )

    if agent is None:
        agent = ReconciliationAgent(session_factory, settings)
    if service is None:
        service = ReconcileService(session_factory, agent, settings)

    app = FastAPI(
        title="Agentic Reconciliation Copilot",
        version=__version__,
        description="LLM proposes duplicate matches with deterministic evidence; "
                    "humans approve every consequential action.",
    )
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.agent = agent
    app.state.service = service

    # ------------------------------------------------------------------ UI
    _ui_file = os.path.join(os.path.dirname(__file__), "static", "index.html")

    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    def ui() -> FileResponse:
        """Human review dashboard (queue, records, traces, eval, audit)."""
        return FileResponse(_ui_file, media_type="text/html")

    # ------------------------------------------------------------- health
    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    def health() -> HealthResponse:
        db_status = "ok"
        try:
            with session_scope(session_factory) as s:
                s.execute(text("SELECT 1"))
        except Exception as exc:  # noqa: BLE001
            db_status = f"error: {exc}"
        return HealthResponse(
            status="ok" if db_status == "ok" else "degraded",
            database=db_status,
            llm_configured=settings.llm_configured,
            model_name=settings.model_name,
            version=__version__,
        )

    # ------------------------------------------------------------- records
    @app.post("/records", status_code=201, tags=["records"])
    def create_record(payload: RecordIn) -> dict[str, Any]:
        with session_scope(session_factory) as s:
            txn = Transaction(**payload.model_dump())
            s.add(txn)
            s.flush()
            return txn.as_dict()

    @app.post("/records/import", status_code=200, tags=["records"])
    async def import_records(file: UploadFile = File(...)) -> dict[str, Any]:
        if not (file.filename or "").lower().endswith(".csv"):
            raise HTTPException(400, "upload a CSV file with a .csv extension")

        content = await file.read(10 * 1024 * 1024 + 1)
        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(400, "CSV file exceeds the 10 MB upload limit")
        if not content:
            raise HTTPException(400, "CSV file is empty")

        try:
            text_content = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(400, "CSV must be UTF-8 encoded") from exc

        reader = csv.DictReader(io.StringIO(text_content))
        if reader.fieldnames is None:
            raise HTTPException(400, "CSV header row is missing")

        def normalize_header(header: str) -> str:
            return (header or "").strip().lower().replace("-", "_").replace(" ", "_")

        aliases = {
            "source": "source",
            "amount": "amount",
            "currency": "currency",
            "date": "value_date",
            "value_date": "value_date",
            "transaction_date": "value_date",
            "counterparty": "counterparty_name",
            "counterparty_name": "counterparty_name",
            "name": "counterparty_name",
            "reference": "reference",
            "utr": "reference",
            "description": "description",
            "narration": "description",
            "external_ref": "external_ref",
            "external_reference": "external_ref",
            "truth_group": "truth_group",
        }
        normalized_rows: list[dict[str, str]] = []
        for raw_row in reader:
            normalized = {}
            for raw_header, value in raw_row.items():
                if raw_header is None:
                    continue
                canonical = aliases.get(normalize_header(raw_header))
                if canonical:
                    normalized[canonical] = (value or "").strip()
            normalized_rows.append(normalized)

        if len(normalized_rows) > 5000:
            raise HTTPException(400, "CSV exceeds the 5,000 row import limit")

        created: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        with session_scope(session_factory) as s:
            for row_number, row in enumerate(normalized_rows, start=2):
                try:
                    amount = Decimal(row.get("amount", ""))
                    if not amount.is_finite() or amount <= 0:
                        raise InvalidOperation
                    source = row.get("source", "").lower()
                    if source not in ("bank", "ledger"):
                        raise ValueError("source must be 'bank' or 'ledger'")

                    payload = RecordIn(
                        source=source,
                        amount=float(amount),
                        currency=row.get("currency") or "INR",
                        value_date=row["value_date"],
                        counterparty_name=row["counterparty_name"],
                        reference=row.get("reference") or None,
                        description=row.get("description") or None,
                        external_ref=row.get("external_ref") or None,
                        truth_group=row.get("truth_group") or None,
                    )
                    txn = Transaction(**payload.model_dump())
                    s.add(txn)
                    s.flush()
                    created.append(txn.as_dict())
                except (KeyError, InvalidOperation, ValidationError, ValueError) as exc:
                    if isinstance(exc, ValidationError):
                        detail = "; ".join(
                            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                            for err in exc.errors()
                        )
                    else:
                        detail = str(exc) or "invalid row"
                    errors.append({"row": row_number, "error": detail})

        return {
            "filename": file.filename,
            "total_rows": len(normalized_rows),
            "created": len(created),
            "skipped": len(errors),
            "errors": errors[:100],
        }

    @app.get("/records", tags=["records"])
    def list_records(
        source: str | None = Query(default=None),
        limit: int = Query(default=50, le=500),
    ) -> list[dict[str, Any]]:
        stmt = select(Transaction).order_by(Transaction.id.desc()).limit(limit)
        if source:
            stmt = stmt.where(Transaction.source == source)
        with session_scope(session_factory) as s:
            return [t.as_dict() for t in s.scalars(stmt)]

    @app.get("/records/{record_id}", tags=["records"])
    def get_record(record_id: int) -> dict[str, Any]:
        with session_scope(session_factory) as s:
            txn = s.get(Transaction, record_id)
            if txn is None:
                raise HTTPException(404, f"transaction {record_id} not found")
            return txn.as_dict()

    # ----------------------------------------------------------- reconcile
    @app.post("/reconcile/{record_id}", tags=["reconcile"])
    def reconcile(record_id: int) -> dict[str, Any]:
        if not settings.llm_configured:
            raise HTTPException(
                503,
                "LLM not configured: set OPENAI_API_KEY (and optionally "
                "OPENAI_BASE_URL / MODEL_NAME) before running reconciliation.",
            )
        try:
            outcome = service.reconcile_record(record_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        return outcome.as_dict()

    # ------------------------------------------- proposals & review queue
    @app.get("/proposals", tags=["review"])
    def list_proposals(
        status: str | None = Query(default=None),
        limit: int = Query(default=100, le=500),
    ) -> list[dict[str, Any]]:
        stmt = select(MatchProposal).order_by(MatchProposal.id.desc()).limit(limit)
        if status:
            stmt = stmt.where(MatchProposal.status == status)
        with session_scope(session_factory) as s:
            return [p.as_dict() for p in s.scalars(stmt)]

    @app.get("/proposals/{proposal_id}", tags=["review"])
    def get_proposal(proposal_id: int) -> dict[str, Any]:
        with session_scope(session_factory) as s:
            p = s.get(MatchProposal, proposal_id)
            if p is None:
                raise HTTPException(404, f"proposal {proposal_id} not found")
            return p.as_dict()

    @app.get("/review-queue", tags=["review"])
    def review_queue() -> dict[str, Any]:
        with session_scope(session_factory) as s:
            items = get_queue(s)
            payload = [p.as_dict() for p in items]
        bands: dict[str, int] = {}
        for item in payload:
            bands[item["status"]] = bands.get(item["status"], 0) + 1
        return {"count": len(payload), "bands": bands, "items": payload}

    @app.post("/proposals/{proposal_id}/approve", tags=["review"])
    def approve_proposal(proposal_id: int, payload: ReviewActionIn) -> dict[str, Any]:
        """CONSEQUENTIAL: resolves the pair as a duplicate. Requires confirm=true."""
        with session_scope(session_factory) as s:
            try:
                p = queue_approve(s, proposal_id, actor=payload.actor,
                                  confirm=payload.confirm, note=payload.note)
            except LookupError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                msg = str(exc)
                if "already approved" in msg or "was rejected" in msg:
                    raise HTTPException(409, msg) from exc
                raise HTTPException(400, msg) from exc
            audit = s.scalars(
                select(AuditLog).where(AuditLog.entity_id == proposal_id,
                                       AuditLog.action == "approve")
                .order_by(AuditLog.id.desc())).first()
            result = p.as_dict()
            result["audit_id"] = audit.id if audit else None
            return result

    @app.post("/proposals/{proposal_id}/reject", tags=["review"])
    def reject_proposal(proposal_id: int, payload: ReviewActionIn) -> dict[str, Any]:
        """CONSEQUENTIAL: closes the proposal. Requires an actor."""
        with session_scope(session_factory) as s:
            try:
                p = queue_reject(s, proposal_id, actor=payload.actor,
                                 reason=payload.reason)
            except LookupError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                msg = str(exc)
                if "already approved" in msg:
                    raise HTTPException(409, msg) from exc
                raise HTTPException(400, msg) from exc
            audit = s.scalars(
                select(AuditLog).where(AuditLog.entity_id == proposal_id,
                                       AuditLog.action == "reject")
                .order_by(AuditLog.id.desc())).first()
            result = p.as_dict()
            result["audit_id"] = audit.id if audit else None
            return result

    # -------------------------------------------------------------- traces
    @app.get("/traces/{run_id}", tags=["traces"])
    def get_traces(run_id: str) -> dict[str, Any]:
        with session_scope(session_factory) as s:
            spans = list(s.scalars(
                select(AgentTrace).where(AgentTrace.run_id == run_id)
                .order_by(AgentTrace.id.asc())))
        if not spans:
            raise HTTPException(404, f"no traces for run {run_id}")
        tools = [sp.name for sp in spans if sp.span_kind == "tool"]
        return {
            "run_id": run_id,
            "span_count": len(spans),
            "tools_called": tools,
            "spans": [sp.as_dict() for sp in spans],
        }

    @app.get("/audit", tags=["traces"])
    def list_audit(limit: int = Query(default=100, le=500)) -> list[dict[str, Any]]:
        with session_scope(session_factory) as s:
            rows = s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit))
            return [r.as_dict() for r in rows]

    # ---------------------------------------------------------------- eval
    @app.post("/eval/run", tags=["eval"])
    def run_eval(payload: EvalRunIn | None = None) -> dict[str, Any]:
        if not settings.llm_configured:
            raise HTTPException(503, "LLM not configured: set OPENAI_API_KEY.")
        from ..eval.harness import run_evaluation  # deferred import

        payload = payload or EvalRunIn()
        metrics, run = run_evaluation(
            session_factory, service.agent, settings,
            seed=payload.seed, pairs=payload.pairs,
        )
        return {"run": run.as_dict(), "metrics": metrics}

    @app.get("/eval/{run_id}", tags=["eval"])
    def get_eval(run_id: int) -> dict[str, Any]:
        with session_scope(session_factory) as s:
            row = s.get(EvaluationRun, run_id)
            if row is None:
                raise HTTPException(404, f"evaluation run {run_id} not found")
            return row.as_dict()

    @app.get("/eval/{run_id}/report", response_class=PlainTextResponse, tags=["eval"])
    def get_eval_report(run_id: int) -> str:
        with session_scope(session_factory) as s:
            row = s.get(EvaluationRun, run_id)
        if row is None or not row.report_path:
            raise HTTPException(404, f"report for run {run_id} not found")
        if not os.path.exists(row.report_path):
            raise HTTPException(404, "report file missing on disk")
        with open(row.report_path, encoding="utf-8") as fh:
            return fh.read()

    return app


def main() -> None:  # pragma: no cover - convenience entrypoint
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=8000)


# No module-level `app` instance: run with the factory —
#   uvicorn recon_copilot.api.app:create_app --factory
