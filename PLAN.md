# PLAN — Agentic Reconciliation Copilot with Human Review

> **Status:** PLANNED — BUILD BEFORE USE
> **Stack:** Python 3.11+ · LangChain (tool-calling agent) · FastAPI · PostgreSQL · Docker
> **Domain:** banking / ledger transaction reconciliation
> **Data:** synthetic generator with ground truth (labeled duplicates + hard negatives)

---

## 1. Problem statement

Finance teams must match payment/transaction records between two systems (e.g. bank
statement vs. internal ledger). Static rules break on messy data (typos, fee-adjusted
amounts, shifted dates, reference formats). A raw LLM is non-deterministic and must not
be trusted with consequential actions.

We build a **copilot** that:

1. uses **deterministic similarity tools** to propose duplicate-record matches with
   explainable evidence,
2. **routes low-confidence cases to a human-review queue** (abstains instead of guessing),
3. **requires explicit human approval before any consequential action** (resolution/merge),
4. **logs traces** of every LLM/tool step, and
5. **evaluates** tool-call accuracy, abstention behavior, and resolution quality.

## 2. Goals

| # | Goal |
|---|------|
| G1 | Agent proposes match / no-match / abstain per candidate pair, with confidence + evidence |
| G2 | Deterministic, unit-tested similarity tools (no randomness, no LLM in scoring) |
| G3 | Low-confidence and abstained cases routed to a human review queue with priority |
| G4 | Consequential actions (approve/reject → resolution) gated on explicit human confirmation + audit log |
| G5 | Full per-run traces: LLM calls, tool calls, args, outputs, latency, tokens |
| G6 | Reproducible evaluation harness with three metric families (see §9) |

## 3. Non-goals

- No autonomous auto-merge, ever — approval is always a human action (G4).
- Not a big-data engine: blocking runs in-process (fine to ~10⁵ records; production
  path = SQL/pg_trgm indexes, noted in §12).
- No fine-tuning; a single tool-calling chat model behind an OpenAI-compatible endpoint.

## 4. Key design decisions

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | Similarity tools are **pure deterministic functions** wrapped as LangChain tools | Reproducible scores; evidence is auditable; evals are stable |
| D2 | **Blocking outside the LLM** (deterministic candidate generation) | Avoids O(n²) pairs and token blow-up; LLM only judges candidates |
| D3 | **LLM tool-calling agent** chooses tools and interprets scores (per stakeholder choice) | Handles messy/ambiguous fields; still bounded by deterministic tools |
| D4 | Final decision emitted as **structured output** (`response_format=MatchDecision`); the agent has **no write tools** | Agent can only *propose*; the decision lands in agent state + traces, persistence stays in the service layer |
| D5 | **Two-band queue**: `pending_approval` (conf ≥ T_propose) vs `needs_review` (low conf or abstain) | Fast-lane for obvious matches, human attention where it matters |
| D6 | Resolution **only** via `POST /proposals/{id}/approve` with `actor` + `confirm: true` | Explicit approval before consequential actions; audit-logged |
| D7 | **Evidence integrity check**: claimed tools ⊆ tools actually in trace, else downgrade to `needs_review` | LLM cannot fabricate evidence that bypasses review |
| D8 | **Synthetic labeled data** → automated metric regression in CI | Measures all three metric families without manual labeling |

## 5. Milestones

| M | Deliverable | Acceptance |
|---|-------------|------------|
| M0 | `PLAN.md`, `ARCHITECTURE.md` | Docs review |
| M1 | DB models, session layer, synthetic generator with `truth_group` | Generator yields planted duplicates + hard negatives; labels verified |
| M2 | Deterministic tools + blocking + composite score | Unit tests green; scores monotonic/deterministic |
| M3 | LangChain agent + prompts + trace callback | Fake-LLM test: tool sequence recorded; submit tool is the only write path |
| M4 | FastAPI service + review queue + approval gate + audit | API tests green; approve without `confirm` → 400; no path resolves without approval |
| M5 | Evaluation harness + report (TCA, abstention, P/R/F1, risk–coverage) | Eval run produces JSON + Markdown report on seeded data |
| M6 | Dockerfile, docker-compose (Postgres + API), `.env.example`, README | `docker compose up` runs the stack; quickstart reproduces eval |

## 6. Data model (PostgreSQL)

| Table | Purpose |
|-------|---------|
| `transactions` | Reconciled records: `source` (bank/ledger), `external_ref`, `amount`, `currency`, `value_date`, `counterparty_name`, `reference`, `description`; `truth_group` = synthetic ground-truth cluster (NULL for real data) |
| `match_proposals` | One per judged pair: `decision` (match/no_match/abstain), `confidence`, `status` (`needs_review` / `pending_approval` / `approved` / `rejected`), `rationale`, `evidence` JSON, `run_id`, reviewer fields |
| `agent_traces` | Span-level trace: `run_id`, `parent_run_id`, `kind` (llm/tool/chain), `name`, `inputs`, `outputs`, `error`, `latency_ms`, token counts |
| `evaluation_runs` | Config + metrics JSON per eval execution |
| `audit_log` | Every consequential action: actor, action, entity, payload snapshot, timestamp |

## 7. Agent loop (one candidate pair)

```
1. [deterministic] blocking → candidate pairs for record R
2. for each top-K pair (L, R):
   a. user message = both records' fields + task policy
   b. LLM calls comparison tools (compare_reference/amount/date/names/description)
   c. tools return {score, match, method, detail}  ← deterministic
   d. LLM optionally calls get_transaction to verify raw fields
   e. LLM emits structured MatchDecision(decision, confidence, rationale, evidence)
      — its only output channel; there is no tool that writes to the database
3. [policy] classify(decision, confidence) → needs_review | pending_approval | no proposal
4. [guardrail] evidence ⊆ trace tools, else downgrade to needs_review
5. persist proposal + trace spans
```

The agent never writes to `transactions` and never resolves a match (D4).

## 8. Review queue semantics

| Band | Condition | Queue status | Meaning |
|------|-----------|--------------|---------|
| Fast lane | decision=match, conf ≥ `PROPOSE_THRESHOLD` (0.85), evidence verified | `pending_approval` | Reviewer confirms or rejects quickly |
| Human review | abstain, or 0.55 ≤ conf < 0.85, or evidence check failed | `needs_review` | Low-confidence case routed to human |
| No proposal | decision=no_match, or conf < 0.55 | — (trace only) | Rejection; measurable in eval as false-match/false-abstain |

**Consequential action:** only `POST /proposals/{id}/approve` (requires `actor` and
`confirm: true`) transitions to `approved` and writes the resolution + `audit_log` row.
`reject` likewise requires `actor` and stores the reason.

## 9. Evaluation methodology

Labeled pairs come from the synthetic generator (`truth_group` equality = true duplicate).

### 9.1 Tool-call accuracy
For pair *p*, `required(p)` = comparison tools for material fields present in both
records (amount, date, name always; reference/description when both non-null).

```
TCA = Σ_p |required(p) ∩ called(p)| / Σ_p |required(p)|
hallucinated_tool_rate = calls to unknown tools / total calls   (framework → target 0)
```

### 9.2 Abstention behavior (on labeled pos/neg pairs)
```
abstain_rate_neg = abstains / true negatives     (↑ better: agent defers on tricky negatives)
abstain_rate_pos = abstains / true positives     (↓ better: no needless deferral)
false_match_rate = match decisions / true negatives   (↓↓ critical)
deferral_rate    = abstains / all pairs
risk–coverage curve: sweep confidence threshold T over proposals → precision vs coverage
```

### 9.3 Resolution quality
```
precision = TP / (TP + FP)   recall = TP / (TP + FN)   F1
  counted over pairs whose final status would be *proposed* (decision=match, conf ≥ T)
deferred (needs_review) reported separately = expected human queue load
auto-precision = precision of the pending_approval band alone (what humans rubber-stamp)
```

Report written to `eval_reports/<run>.md` + `.json` and stored in `evaluation_runs`.

## 10. API surface

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/records` | Ingest a transaction (bank or ledger side) |
| GET | `/records`, `/records/{id}` | Inspect |
| POST | `/reconcile/{record_id}` | Run agent against blocked candidates → proposals |
| GET | `/proposals?status=` | List proposals |
| GET | `/review-queue` | Queue view grouped by band |
| POST | `/proposals/{id}/approve` | **Consequential**: `{actor, confirm:true}` → resolve + audit |
| POST | `/proposals/{id}/reject` | `{actor, reason}` → close + audit |
| GET | `/traces/{run_id}` | Span timeline for a run |
| POST | `/eval/run` | Execute evaluation harness |
| GET | `/eval/{id}` | Metrics JSON |
| GET | `/health` | Liveness + DB + LLM key presence |

## 11. Testing strategy

- **Unit:** tools (determinism, monotonicity, edge cases), blocking (planted dup found,
  self excluded), policy bands, evidence guardrail.
- **API:** FastAPI `TestClient` with SQLite + **fake scripted LLM** (no network/key);
  asserts approval gate, queue routing, trace persistence.
- **Eval smoke:** tiny labeled set through harness → metrics well-formed.

## 12. Risks & mitigations

| Risk | Mitigation |
|------|------------|
| LLM skips required tools | Prompt mandate + TCA metric + downgrade guardrail (D7) |
| LLM fabricates evidence scores | Evidence integrity check vs trace (D7) |
| Confidence not calibrated | Eval risk–coverage curve; thresholds configurable |
| Blocking misses true pair (recall ceiling) | Union of ref / amount+date / name+amount keys; eval reports blocking recall separately |
| No API key in dev | `.env` config; API degrades gracefully (`/health` reports LLM status); tests use fake LLM |
| SQLite vs Postgres drift | SQLAlchemy 2.0 portable types; compose runs Postgres + `pg_trgm` for future fuzzy SQL |

## 13. Runbook

See `README.md` for quickstart (local + Docker), API examples, and how to reproduce
the evaluation report.
