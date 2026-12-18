"""Seed the database with synthetic ground-truth data.

    PYTHONPATH=src python -m recon_copilot.seed --true-pairs 40
"""

from __future__ import annotations

import argparse
from decimal import Decimal

from .config import get_settings
from .db.models import Transaction
from .db.session import init_db, make_engine, make_session_factory, session_scope
from .eval.dataset import generate_dataset


def seed(seed_val: int, n_true: int, n_hard: int, n_filler: int,
         database_url: str | None = None) -> dict:
    settings = get_settings()
    url = database_url or settings.database_url
    if url.startswith("sqlite:///"):
        import os
        path = url.removeprefix("sqlite:///")
        if path and path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    engine = make_engine(url)
    init_db(engine)
    factory = make_session_factory(engine)

    ds = generate_dataset(seed=seed_val, n_true=n_true, n_hard_neg=n_hard,
                          n_filler=n_filler)
    with session_scope(factory) as s:
        bank_ids, ledger_ids = [], []
        for recs, bucket in ((ds.bank, bank_ids), (ds.ledger, ledger_ids)):
            for r in recs:
                txn = Transaction(
                    source=r.source, amount=Decimal(str(r.amount)),
                    currency=r.currency, value_date=r.value_date,
                    counterparty_name=r.counterparty_name,
                    reference=r.reference, description=r.description,
                    external_ref=r.external_ref, truth_group=r.truth_group,
                )
                s.add(txn)
                s.flush()
                bucket.append(txn.id)

    summary = ds.summary()
    summary.update({
        "database": url,
        "sample_true_pair": [bank_ids[ds.true_pairs[0][0]],
                             ledger_ids[ds.true_pairs[0][1]]] if ds.true_pairs else None,
        "sample_hard_neg_pair": [bank_ids[ds.hard_neg_pairs[0][0]],
                                 ledger_ids[ds.hard_neg_pairs[0][1]]]
        if ds.hard_neg_pairs else None,
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic reconciliation data")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--true-pairs", type=int, default=40)
    parser.add_argument("--hard-negatives", type=int, default=20)
    parser.add_argument("--filler", type=int, default=40)
    parser.add_argument("--database-url", type=str, default=None)
    args = parser.parse_args()
    summary = seed(args.seed, args.true_pairs, args.hard_negatives,
                   args.filler, args.database_url)
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
