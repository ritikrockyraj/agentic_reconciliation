"""Unit tests: deterministic blocking (M2)."""

from __future__ import annotations

from datetime import date, timedelta

from recon_copilot.db.models import Transaction
from recon_copilot.tools.blocking import blocking_keys, find_candidates, blocking_recall


def txn(id_: int, source: str, amount: float, day: date, name: str,
        ref: str | None = None, desc: str | None = None) -> Transaction:
    return Transaction(
        id=id_, source=source, amount=amount, value_date=day,
        counterparty_name=name, reference=ref, description=desc,
        currency="INR",
    )


DAY = date(2026, 3, 10)


def test_self_and_same_source_excluded():
    a = txn(1, "bank", 100.0, DAY, "Acme")
    same_side = [txn(2, "bank", 100.0, DAY, "Acme")]
    assert find_candidates(a, same_side) == []


def test_reference_key_finds_pair_across_sources():
    a = txn(1, "bank", 100.0, DAY, "Acme", ref="UTR-773421")
    b = txn(2, "ledger", 100.0, DAY + timedelta(days=1), "Acme Pvt Ltd", ref="utr 773421")
    noise = txn(3, "ledger", 500.0, DAY, "Other Co", ref="UTR-999999")
    out = find_candidates(a, [b, noise])
    assert [c.id for c in out] == [2]


def test_amount_and_date_keys_catch_fee_adjusted_pair():
    # no shared name, no ref: found via amount-bucket + date (AMTDATE) overlap
    a = txn(1, "bank", 4500.0, DAY, "Alpha Traders")
    b = txn(2, "ledger", 4495.0, DAY + timedelta(days=2), "Beta Industries")
    c = txn(3, "ledger", 9900.0, DAY + timedelta(days=2), "Gamma Ltd")  # far amount
    out = find_candidates(a, [b, c])
    assert 2 in [x.id for x in out]
    assert 3 not in [x.id for x in out]


def test_shifted_date_within_spread_still_blocks():
    a = txn(1, "bank", 250.0, DAY, "X")
    b = txn(2, "ledger", 250.0, DAY + timedelta(days=2), "Y")  # same AMT1 key
    out = find_candidates(a, [b])
    assert [c.id for c in out] == [2]


def test_unrelated_records_produce_no_candidates():
    a = txn(1, "bank", 1234.0, DAY, "Acme", ref="UTR-1")
    b = txn(2, "ledger", 8765.0, DAY + timedelta(days=10), "Zeta", ref="UTR-2")
    assert find_candidates(a, [b]) == []


def test_candidate_order_is_shared_key_count_then_id():
    a = txn(1, "bank", 500.0, DAY, "Acme", ref="UTR-500")
    strong = txn(3, "ledger", 500.0, DAY, "Acme", ref="UTR-500")        # shared REF+AMT+NAME+DATE
    weak = txn(2, "ledger", 510.0, DAY + timedelta(days=5), "Acme")     # shared AMT10-ish + NAME
    out = find_candidates(a, [weak, strong])
    assert [c.id for c in out] == [3, 2]


def test_blocking_recall_on_planted_pair():
    a = txn(1, "bank", 780.0, DAY, "Deepak", ref="NEFT2244")
    b = txn(2, "ledger", 780.0, DAY + timedelta(days=1), "Deepak Kumar", ref="2244")
    assert blocking_recall([a, b], [(1, 2)]) == 1.0
    assert "REF:2244" in blocking_keys(b) or any(k.startswith("AMT1:") for k in blocking_keys(b))
