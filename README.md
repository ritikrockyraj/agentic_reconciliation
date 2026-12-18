# Agentic Reconciliation Copilot with Human Review

An agent that proposes **duplicate transaction matches** between two systems (bank ↔
ledger) using **deterministic similarity tools**, **abstains** when uncertain, routes
low-confidence cases to a **human-review queue**, and **never resolves a match without
explicit approval** — with full traces and a measurable evaluation harness.

> **Stack:** Python · LangChain (tool-calling agent) · FastAPI · PostgreSQL · Docker
> **Docs:** [`PLAN.md`](PLAN.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md)
> **Live demo:** https://api-production-e2ac6df0.up.railway.app
> **Human review dashboard:** https://api-production-e2ac6df0.up.railway.app/ui
> **Interactive API docs:** https://api-production-e2ac6df0.up.railway.app/docs

## Importing bank and ledger data

Open the [live dashboard](https://api-production-e2ac6df0.up.railway.app/ui), go to
**Records**, download the CSV template, fill in the data, and upload it.

Required CSV columns:

```csv
source,amount,currency,value_date,counterparty_name,reference,description,external_ref,truth_group
bank,1250.50,INR,2026-12-19,ABC Traders,UPI12345,Invoice payment,BANK-001,
ledger,1250.50,INR,2026-12-19,ABC Traders,UPI12345,Invoice 5521,LEDGER-001,
```

`source` must be `bank` or `ledger`. `amount`, `value_date`, and
`counterparty_name` are required. The bulk API endpoint is:

```bash
curl -F "file=@reconciliation_template.csv" \
  https://api-production-e2ac6df0.up.railway.app/records/import
```

## How it works

```
record ──► blocking (deterministic) ──► top-K candidate pairs
                                            │
              ┌─────────────────────────────▼──────────────────────────────┐
              │ LangChain tool-calling agent (LLM)                         │
              │  calls: compare_reference / amount / date / names /        │
              │         description  ·  get_transaction                    │
              │  returns: structured MatchDecision(match|no_match|abstain) │
              └─────────────────────────────┬──────────────────────────────┘
                                            │
        policy band + evidence guardrail (claimed ⊆ trace, required ⊆ called)
                     │                              │
      conf ≥ 0.85 ───┴───► pending_approval   abstain / 0.55–0.85 ──► needs_review
                     │                              │
                     └──────────► HUMAN REVIEW QUEUE ◄──────────────┘
                                      │
                    POST /proposals/{id}/approve  {actor, confirm:true}
                                      │  ← the ONLY path to resolution
                                      ▼
                              approved + audit_log row
```

**Design guarantees**

| Guarantee | Mechanism |
|---|---|
| Scores are trustworthy | tools are pure deterministic functions (unit-tested, no LLM in scoring) |
| The LLM can't skip hard fields | required-tool check per pair (TCA metric + downgrade guardrail) |
| The LLM can't fabricate evidence | every claimed tool must appear in the run's trace |
| The LLM can't act | no write tools; decisions are structured output only |
| Nothing consequential happens silently | `approve` requires `actor` + `confirm:true`, writes `audit_log` |
| Uncertainty becomes work, not errors | `abstain` always routes to the human queue |

## Quickstart (local, SQLite)

```bash
cd reconciliation-copilot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

cp .env.example .env          # then put your OPENAI_API_KEY in .env

python -m recon_copilot.seed --true-pairs 40      # synthetic data w/ ground truth

uvicorn recon_copilot.api.app:create_app --factory --port 8000
```

### Walkthrough

```bash
# 1. health — shows DB status + whether the LLM is configured
curl localhost:8000/health

# 2. look at seeded records
curl localhost:8000/records?limit=3

# 3. run the agent on one record (needs OPENAI_API_KEY in .env)
curl -X POST localhost:8000/reconcile/1

# 4. human review queue, grouped by band
curl localhost:8000/review-queue

# 5. inspect evidence (deterministic tool results recomputed server-side)
curl localhost:8000/proposals/1

# 6. approve — CONSEQUENTIAL: confirm:true is mandatory
curl -X POST localhost:8000/proposals/1/approve \
  -H 'Content-Type: application/json' \
  -d '{"actor":"uma","confirm":true,"note":"UTR verified in bank portal"}'
# without confirm -> 400. always. no exceptions.

# 7. trace every LLM/tool step of the run that produced it
curl localhost:8000/traces/<run_id>

# 8. audit trail of consequential actions
curl localhost:8000/audit
```

## Evaluation

```bash
curl -X POST localhost:8000/eval/run -H 'Content-Type: application/json' -d '{}'
curl localhost:8000/eval/1            # metrics JSON
curl localhost:8000/eval/1/report     # markdown report (also eval_reports/eval_1.md)
```

The harness generates labeled synthetic data (planted duplicates + hard negatives),
runs the **same** blocking + agent path as production, and scores three families
(definitions in `PLAN.md §9`):

1. **Tool-call accuracy** — fraction of required comparison tools actually invoked;
   hallucinated-tool rate (framework-enforced → 0).
2. **Abstention behavior** — abstain rate on positives (↓) vs negatives (↑),
   false-match rate on negatives (↓↓), deferral rate, risk–coverage sweep.
3. **Resolution quality** — precision / recall / F1 of proposed matches vs ground
   truth (blocking misses count as FN), auto-band precision, deferred queue load.

Blocking recall is reported separately as the ceiling on everything else.

## Tests

```bash
pytest            # 58 tests: tools · blocking · policy · guardrails ·
                  # agent e2e (scripted LLM) · API lifecycle · eval smoke
```

No API key or network needed — the agent e2e tests drive the real `create_agent`
loop with a scripted model.

## Docker (Postgres)

```bash
export OPENAI_API_KEY=sk-...
docker compose up --build

# seed synthetic data inside the container
docker compose exec api python -m recon_copilot.seed --true-pairs 40

# API on http://localhost:8000  ·  Postgres on localhost:5432
```

## Configuration

See `.env.example`. Key knobs: `OPENAI_API_KEY` / `OPENAI_BASE_URL` (any
OpenAI-compatible endpoint), `PROPOSE_THRESHOLD` (fast-lane confidence),
`REVIEW_THRESHOLD` (drop floor), `MAX_CANDIDATES` (top-K per record),
`DATABASE_URL` (SQLite dev → Postgres in compose).

## Repository layout

```
src/recon_copilot/
├── config.py              # pydantic-settings
├── db/                    # SQLAlchemy 2.0 models + sessions
├── tools/                 # similarity (deterministic) · blocking · composite
├── agent/                 # prompts · copilot (create_agent) · policy · evidence
├── service.py             # reconcile pipeline: blocking→agent→queue
├── review/queue.py        # enqueue · approve/gate · reject · audit
├── tracing/trace.py       # LangChain callback → agent_traces spans
├── api/                   # FastAPI (create_app factory)
├── eval/                  # synthetic ground truth · harness · report
└── seed.py                # CLI data seeding
tests/                     # 58 unit + e2e + API + eval tests
```

## Status

M0–M6 complete: docs, data layer, deterministic tools, LLM agent with tracing,
API + approval gate, evaluation harness, Docker packaging. **Before production
use:** point `DATABASE_URL` at Postgres (compose does), set a real
`OPENAI_API_KEY`, run `POST /eval/run` against your thresholds, and review the
report before enabling the fast lane for your team.
