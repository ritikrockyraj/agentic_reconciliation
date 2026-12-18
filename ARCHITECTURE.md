# ARCHITECTURE — Agentic Reconciliation Copilot

## 1. Component overview

```
                 ┌────────────────────────────────────────────────────────────┐
                 │                      FastAPI (api/)                        │
                 │  /records  /reconcile  /review-queue  /approve  /traces    │
                 └───────┬───────────────────────────────┬────────────────────┘
                         │                               │
              ┌──────────▼──────────┐         ┌──────────▼──────────┐
              │   Reconcile service │         │   Review service    │
              │  (agent/pipeline)   │         │  queue + approve    │
              └──────────┬──────────┘         └──────────┬──────────┘
                         │                               │
     ┌───────────────────▼───────────────────┐           │
     │        LangChain tool-calling agent   │           │
     │  prompt → LLM → tool calls → submit  │           │
     └───┬───────────────┬───────────────┬───┘           │
         │               │               │               │
┌────────▼──────┐ ┌──────▼───────┐ ┌─────▼────────┐      │
│  blocking.py  │ │ similarity   │ │ trace        │      │
│  (candidates, │ │ tools (pure, │ │ callback →   │      │
│   no LLM)     │ │ deterministic│ │ agent_traces │      │
└────────┬──────┘ └──────┬───────┘ └─────┬────────┘      │
         │               │               │               │
         └───────────────┴───────┬───────┴───────────────┘
                                 ▼
                        ┌────────────────┐      ┌──────────────┐
                        │  PostgreSQL    │      │  eval/       │
                        │  transactions  │◄─────│  harness +   │
                        │  proposals     │      │  report      │
                        │  traces/audit  │      └──────────────┘
                        └────────────────┘
```

**Boundary rule:** the LLM may only *read* (comparison tools, `get_transaction`) and
*propose* (structured `MatchDecision` via `response_format` — it has no write tools).
All writes to proposal status go through the API's review endpoints; `approved`
(resolution) requires explicit human confirmation.

## 2. Reconcile sequence

```
client        API          blocking       agent (LLM)       tools          DB
  │            │              │              │               │             │
  │ POST /reconcile/42       │              │               │             │
  ├───────────►│              │              │               │             │
  │            │─ load record 42 ────────────────────────────►│ (read)     │
  │            │─ candidate pool (other source) ─────────────►│ (read)     │
  │            │─ blocking keys ──► top-K pairs               │             │
  │            │              │              │               │             │
  │            │─ run LLM loop per pair ────►│               │             │
  │            │              │       call compare_amount ───►│ score      │
  │            │              │       call compare_date ─────►│ score      │
  │            │              │       call compare_names ────►│ score      │
  │            │              │       call submit_proposal ──►│ decision   │
  │            │              │              │               │             │
  │            │─ policy: band(decision, conf) + evidence check           │
  │            │─ persist proposals + trace spans ───────────────────────►│
  │◄───────────┤  {run_id, proposals:[{id, status, confidence}]}          │
```

## 3. Approval gate (consequential action)

```
reviewer      API                    DB
  │            │                      │
  │ POST /proposals/7/approve         │
  │ {actor:"uma", confirm:true}       │
  ├───────────►│ validate confirm==true (else 400)
  │            │ status: pending_approval → approved
  │            │ decided_at, reviewer set
  │            │ INSERT audit_log (action=approve, snapshot)
  │            ├─────────────────────►│
  │◄───────────┤ 200 {status:"approved", audit_id}
```

No other endpoint transitions a proposal to `approved`.

## 4. Persistence model

```
transactions          match_proposals        agent_traces
─────────────         ───────────────        ────────────
id PK                 id PK                  id PK
source (bank|ledger)  left_id FK→transactions run_id (indexed)
external_ref          right_id FK            parent_run_id
amount  NUMERIC(18,2) decision              kind (llm|tool|chain)
currency              confidence             name
value_date DATE       status                 inputs JSON
counterparty_name     rationale              outputs JSON
reference             evidence JSON          error
description           run_id                 latency_ms
truth_group (eval)    reviewer, review_note  tokens_in/out
created_at            created_at, decided_at created_at
                      ───────────────        evaluation_runs
                      audit_log              ───────────────
                      ───────────────        id, created_at, config JSON
                      id, entity_type,       metrics JSON, status
                      entity_id, action,
                      actor, payload JSON
```

Portable types (SQLAlchemy 2.0) so dev runs on SQLite and production on PostgreSQL;
`docker-compose.yml` pins `postgres:16`.

## 5. Configuration surface (env / `.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `DATABASE_URL` | `sqlite:///./data/dev.db` | `postgresql+psycopg://user:pass@db:5432/recon` in compose |
| `OPENAI_API_KEY` | — | Required for live `/reconcile` and `/eval/run` |
| `OPENAI_BASE_URL` | — | Any OpenAI-compatible endpoint (incl. local gateways) |
| `MODEL_NAME` | `gpt-4o-mini` | Tool-calling chat model |
| `PROPOSE_THRESHOLD` | `0.85` | conf ≥ → `pending_approval` band |
| `REVIEW_THRESHOLD` | `0.55` | conf < → no proposal (below) |
| `MAX_CANDIDATES` | `8` | Top-K pairs judged per record |
| `MAX_ITERATIONS` | `12` | Agent step cap |
| `COMPOSITE_WEIGHTS` | ref .30 / amount .25 / name .20 / date .15 / desc .10 | Explainable composite (used in evidence & eval baseline) |

## 6. Repository layout

```
reconciliation-copilot/
├── PLAN.md · ARCHITECTURE.md · README.md
├── requirements.txt · pyproject.toml · .env.example
├── Dockerfile · docker-compose.yml
├── src/recon_copilot/
│   ├── config.py                 # pydantic-settings
│   ├── db/{models,session}.py    # SQLAlchemy 2.0
│   ├── tools/{similarity,blocking,composite}.py
│   ├── agent/{prompts,copilot,policy,evidence,schemas}.py
│   ├── service.py                # reconcile pipeline: blocking→agent→queue
│   ├── review/queue.py
│   ├── tracing/trace.py          # LangChain callback → agent_traces
│   ├── api/{app,deps,...}.py     # FastAPI routers
│   ├── eval/{dataset,harness,report}.py
│   └── seed.py
└── tests/                        # unit + API (fake LLM) + eval smoke
```

## 7. Trace span taxonomy

| kind | Emitted when |
|------|--------------|
| `chain` | agent run start/end (per pair), latency, token totals |
| `llm` | each chat model invocation (prompt hash, response, tokens) |
| `tool` | each tool call: name, args, result JSON, error if any |

Every proposal stores the `run_id` linking to its spans → `GET /traces/{run_id}` returns
the full timeline used in review and in the tool-call-accuracy metric.
