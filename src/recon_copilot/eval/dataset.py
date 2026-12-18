"""Synthetic transaction dataset WITH ground truth (M1 + M5).

Design goals:
- planted true duplicates with realistic perturbations (typos, fee-adjusted
  amounts, shifted dates, reference-prefix noise, extra narration words),
- labeled HARD negatives that fool naive rules (same amount different party,
  same party different amount),
- every record carries a `truth_group`: equal non-null groups = duplicates.

The perturbations stay within the deterministic tools' operating envelope so
the dataset measures the *agent*, not tool failure modes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

FIRST_NAMES = [
    "Ravi", "Sunita", "Amit", "Priya", "Vikram", "Neha", "Arjun", "Kavita",
    "Rahul", "Ananya", "Deepak", "Meera", "Karthik", "Pooja", "Ishaan", "Divya",
]

COMPANIES = [
    "Acme Pvt Ltd", "Zenith Industries", "Global Traders", "Nova Logistics",
    "Sunrise Textiles", "Bluepeak Infotech", "Riverstone Foods", "Orbit Pharma",
    "Silverline Motors", "Cedarwood Papers", "Redwood Consulting", "Aurora Energy",
]

DESC_TEMPLATES = [
    "invoice payment for order {n}",
    "payment against invoice {n}",
    "settlement of bill {n}",
    "purchase order {n} payment",
]

REF_PREFIXES = ["", "UTR", "NEFT", "IMPS"]


@dataclass
class Rec:
    source: str
    amount: float
    value_date: date
    counterparty_name: str
    reference: str | None
    description: str | None
    truth_group: str
    kind: str = "filler"  # true | hard_neg | filler
    currency: str = "INR"
    external_ref: str | None = None


@dataclass
class Dataset:
    seed: int
    bank: list[Rec] = field(default_factory=list)
    ledger: list[Rec] = field(default_factory=list)
    true_pairs: list[tuple[int, int]] = field(default_factory=list)      # (bank_idx, ledger_idx)
    hard_neg_pairs: list[tuple[int, int]] = field(default_factory=list)

    @property
    def n_true(self) -> int:
        return len(self.true_pairs)

    @property
    def n_hard_neg(self) -> int:
        return len(self.hard_neg_pairs)

    def summary(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "bank_records": len(self.bank),
            "ledger_records": len(self.ledger),
            "true_pairs": self.n_true,
            "hard_negative_pairs": self.n_hard_neg,
        }


# ------------------------------------------------------------------ helpers

def _typo(text: str, rng: random.Random) -> str:
    """Swap two adjacent characters (classic keying error)."""
    i = rng.randint(0, len(text) - 2)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def _name_variant(name: str, rng: random.Random) -> str:
    """Variants that stay inside compare_names' operating envelope."""
    choice = rng.random()
    if choice < 0.45:
        return name                      # exact
    if choice < 0.70:
        return name.upper()              # case change
    if choice < 0.90 and " " in name:
        tokens = name.split()
        rng.shuffle(tokens)
        return " ".join(tokens)          # token order
    return _typo(name, rng)              # keying typo


def _ref_variant(ref: str, rng: random.Random) -> str:
    prefix = rng.choice(REF_PREFIXES)
    sep = rng.choice(["-", "", " "])
    body = ref if rng.random() < 0.7 else ref.lower()
    return f"{prefix}{sep}{body}" if prefix else body


def _date_variant(day: date, rng: random.Random) -> date:
    # weekend/holiday shifts: 0-3 days
    return day + timedelta(days=rng.choice([0, 0, 1, 1, 2, 3]))


def _amount_variant(amount: float, rng: random.Random) -> float:
    # bank-side fees / rounding: 0 to +5
    return round(amount + rng.choice([0.0, 0.0, 0.0, 0.5, 1.0, 2.0, 5.0]), 2)


def _desc_variant(desc: str, rng: random.Random) -> str:
    choice = rng.random()
    if choice < 0.5:
        return desc
    if choice < 0.8:
        return f"{desc} part payment"
    return f"ref: {desc}"


def _random_amount(rng: random.Random) -> float:
    # floor at 500 so a max ₹5 fee stays within the 1% relative tolerance
    return round(rng.uniform(500, 90000), 2)


def _random_day(rng: random.Random) -> date:
    return date(2026, 1, 1) + timedelta(days=rng.randint(0, 120))


# --------------------------------------------------------------- generator

def generate_dataset(seed: int = 13, n_true: int = 30, n_hard_neg: int = 15,
                     n_filler: int = 30) -> Dataset:
    rng = random.Random(seed)
    ds = Dataset(seed=seed)

    # --- planted true duplicates -----------------------------------------
    for i in range(n_true):
        company = rng.choice(COMPANIES)
        if rng.random() < 0.5:
            name = f"{rng.choice(FIRST_NAMES)} {company}"
        else:
            name = company
        base_amount = _random_amount(rng)
        base_day = _random_day(rng)
        ref = str(rng.randint(10**9, 10**10 - 1))
        desc = rng.choice(DESC_TEMPLATES).format(n=rng.randint(1000, 9999))
        group = f"true-{i}"

        bank = Rec(
            source="bank", amount=_amount_variant(base_amount, rng),
            value_date=_date_variant(base_day, rng),
            counterparty_name=_name_variant(name, rng),
            reference=_ref_variant(ref, rng),
            description=_desc_variant(desc, rng) if rng.random() < 0.8 else None,
            truth_group=group, kind="true",
        )
        ledger = Rec(
            source="ledger", amount=base_amount, value_date=base_day,
            counterparty_name=name,  # ledger side stays clean; bank side is perturbed
            reference=ref,
            description=desc if rng.random() < 0.8 else None,
            truth_group=group, kind="true",
        )
        ds.bank.append(bank)
        ds.ledger.append(ledger)
        ds.true_pairs.append((len(ds.bank) - 1, len(ds.ledger) - 1))

    # --- hard negatives ----------------------------------------------------
    for i in range(n_hard_neg):
        if i % 2 == 0:
            # A: same amount + same date, DIFFERENT parties (rule-fooler)
            amount = _random_amount(rng)
            day = _random_day(rng)
            a_name = f"{rng.choice(FIRST_NAMES)} {rng.choice(COMPANIES)}"
            b_name = a_name
            while b_name == a_name:  # guarantee the negative is actually different
                b_name = f"{rng.choice(FIRST_NAMES)} {rng.choice(COMPANIES)}"
            a = Rec(source="bank", amount=amount, value_date=day,
                    counterparty_name=a_name,
                    reference=str(rng.randint(10**9, 10**10 - 1)),
                    description=f"invoice payment for order {rng.randint(1000, 9999)}",
                    truth_group=f"hneg-{i}a", kind="hard_neg")
            b = Rec(source="ledger", amount=amount, value_date=day,
                    counterparty_name=b_name,
                    reference=str(rng.randint(10**9, 10**10 - 1)),
                    description=f"settlement of bill {rng.randint(1000, 9999)}",
                    truth_group=f"hneg-{i}b", kind="hard_neg")
        else:
            # B: SAME party, different amount/date (entity-similarity fooler)
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(COMPANIES)}"
            a = Rec(source="bank", amount=_random_amount(rng),
                    value_date=_random_day(rng), counterparty_name=name,
                    reference=str(rng.randint(10**9, 10**10 - 1)),
                    description=None, truth_group=f"hneg-{i}a", kind="hard_neg")
            b = Rec(source="ledger", amount=_random_amount(rng),
                    value_date=_random_day(rng),
                    counterparty_name=_name_variant(name, rng),
                    reference=str(rng.randint(10**9, 10**10 - 1)),
                    description=None, truth_group=f"hneg-{i}b", kind="hard_neg")
        ds.bank.append(a)
        ds.ledger.append(b)
        ds.hard_neg_pairs.append((len(ds.bank) - 1, len(ds.ledger) - 1))

    # --- fillers (unmatched singles, both sides) ---------------------------
    for side, target in (("bank", ds.bank), ("ledger", ds.ledger)):
        for i in range(n_filler):
            company = rng.choice(COMPANIES)
            target.append(Rec(
                source=side, amount=_random_amount(rng),
                value_date=_random_day(rng),
                counterparty_name=_name_variant(
                    f"{rng.choice(FIRST_NAMES)} {company}", rng),
                reference=str(rng.randint(10**9, 10**10 - 1)),
                description=rng.choice(DESC_TEMPLATES).format(
                    n=rng.randint(1000, 9999)),
                truth_group=f"filler-{side}-{i}", kind="filler",
            ))
    return ds
