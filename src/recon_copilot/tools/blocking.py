"""Deterministic candidate blocking — runs BEFORE the agent, never inside the LLM.

A pair is a candidate if they share at least one key. Keys are deliberately
*composite* so that no single weak signal (like "same day") floods the queue:

    REF:<normalized reference>                    reference/UTR equality
    AMT:<10-rupee bucket ±1 neighbor>             amount equality (fee-tolerant)
    NAME:<sorted name tokens>                     counterparty key (recall aid)
    AMTDATE:<bucket>:<date ±2 days>               amount AND date together (core)
    NAMEAMT:<name>:<bucket>                       name AND amount together

Amount buckets: floor(rupees/10) plus both neighbours, so 4500 vs 4495 (a ₹5
fee) collide, while 4500 vs 9900 never does — including across bucket edges.

Pure functions: unit-testable without a DB. The caller supplies the opposite-side
pool (loaded from DB by the API/pipeline).
"""

from __future__ import annotations

from datetime import date, timedelta

from ..db.models import Transaction
from ..tools.similarity import normalize_name, normalize_ref

BUCKET_WIDTH = 10          # rupees
DATE_SPREAD_DAYS = 2       # value_date +/- window


def amount_buckets(amount: float) -> set[int]:
    """10-rupee bucket values: own bucket + both neighbours (boundary-safe)."""
    rupees = int(round(float(amount)))
    base = rupees // BUCKET_WIDTH
    return {max(base + offset, 0) * BUCKET_WIDTH for offset in (-1, 0, 1)}


def date_window(value_date: date, spread_days: int = DATE_SPREAD_DAYS) -> set[date]:
    return {value_date + timedelta(days=offset) for offset in range(-spread_days, spread_days + 1)}


def name_key(name: str) -> str:
    return normalize_name(name)


def blocking_keys(record: Transaction) -> set[str]:
    keys: set[str] = set()
    if record.reference:
        ref = normalize_ref(record.reference)
        if ref:
            keys.add(f"REF:{ref}")

    buckets = amount_buckets(float(record.amount))
    for amt in buckets:
        keys.add(f"AMT:{amt}")

    nk = name_key(record.counterparty_name)
    if nk:
        keys.add(f"NAME:{nk}")
        for amt in buckets:
            keys.add(f"NAMEAMT:{nk}:{amt}")

    for d in date_window(record.value_date):
        iso = d.isoformat()
        for amt in buckets:
            keys.add(f"AMTDATE:{amt}:{iso}")
    return keys


def find_candidates(
    record: Transaction,
    pool: list[Transaction],
    limit: int = 8,
) -> list[Transaction]:
    """Return up to `limit` opposite-side records sharing >=1 blocking key with
    `record` (self excluded, same-source excluded). Deterministic order:
    shared-key count desc, then id asc.
    """
    left_keys = blocking_keys(record)
    scored: list[tuple[int, int, Transaction]] = []
    for cand in pool:
        if cand.id == record.id or cand.source == record.source:
            continue
        shared = len(left_keys & blocking_keys(cand))
        if shared > 0:
            scored.append((shared, cand.id, cand))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [cand for _, _, cand in scored[:limit]]


def blocking_recall(
    records: list[Transaction],
    true_pairs: list[tuple[int, int]],
) -> float:
    """Fraction of ground-truth duplicate pairs that survive blocking."""
    if not true_pairs:
        return 1.0
    by_id = {r.id: r for r in records}
    found = 0
    for a_id, b_id in true_pairs:
        a = by_id[a_id]
        pool = [r for r in records if r.source != a.source]
        if b_id in {c.id for c in find_candidates(a, pool, limit=10_000)}:
            found += 1
    return found / len(true_pairs)
