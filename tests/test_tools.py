"""Unit tests: deterministic similarity tools (M2)."""

from __future__ import annotations

from recon_copilot.tools.similarity import (
    compare_amount,
    compare_date,
    compare_description,
    compare_names,
    compare_reference,
    normalize_name,
    normalize_ref,
)


# ---------- normalization ----------

def test_normalize_ref_strips_noise_and_prefixes():
    assert normalize_ref("utr-883745-aa") == normalize_ref("UTR 883745 AA")
    assert normalize_ref("NEFT123456789012") == normalize_ref("123456789012")
    assert normalize_ref(None) == ""


def test_normalize_name_is_order_insensitive():
    assert normalize_name("Infra Pvt Ltd") == normalize_name("Ltd Infra PVT")


# ---------- reference ----------

def test_reference_exact_after_normalization():
    r = compare_reference.invoke({"reference_a": "UTR-123456", "reference_b": "utr 123456"})
    assert r["score"] == 1.0 and r["match"] is True


def test_reference_containment():
    r = compare_reference.invoke({"reference_a": "NEFT99887766", "reference_b": "99887766"})
    assert r["match"] is True and r["score"] >= 0.95


def test_reference_unrelated_is_not_a_match():
    r = compare_reference.invoke({"reference_a": "11112222", "reference_b": "99990000"})
    assert r["match"] is False and r["score"] < 0.5


def test_reference_missing_is_zero():
    r = compare_reference.invoke({"reference_a": "", "reference_b": "123456"})
    assert r["score"] == 0.0 and r["match"] is False


# ---------- amount ----------

def test_amount_exact_match():
    r = compare_amount.invoke({"amount_a": 1500.0, "amount_b": 1500.0})
    assert r["match"] is True and r["score"] == 1.0


def test_amount_within_tolerance_scores_higher_than_far_amount():
    near = compare_amount.invoke({"amount_a": 1500.0, "amount_b": 1500.01})
    far = compare_amount.invoke({"amount_a": 1500.0, "amount_b": 1450.0})
    assert near["score"] > far["score"]
    assert near["match"] is True and far["match"] is False


def test_amount_relative_tolerance_allows_fee():
    r = compare_amount.invoke({"amount_a": 10000.0, "amount_b": 9995.0,
                               "tolerance_rel": 0.01})
    assert r["match"] is True


def test_amount_is_deterministic():
    args = {"amount_a": 99.5, "amount_b": 100.0}
    assert compare_amount.invoke(args) == compare_amount.invoke(args)


# ---------- date ----------

def test_date_within_window():
    r = compare_date.invoke({"date_a": "2026-03-02", "date_b": "2026-03-04"})
    assert r["match"] is True and r["detail"]["days_apart"] == 2


def test_date_outside_window_is_no_match_but_decays_gracefully():
    r = compare_date.invoke({"date_a": "2026-03-02", "date_b": "2026-03-20"})
    assert r["match"] is False and 0.0 <= r["score"] < 0.5


def test_date_bad_input_is_safe():
    r = compare_date.invoke({"date_a": "not-a-date", "date_b": "2026-03-02"})
    assert r["match"] is False and r["method"] == "parse-error"


# ---------- names ----------

def test_name_typo_still_matches():
    r = compare_names.invoke({"name_a": "Jhon Smith", "name_b": "John Smith"})
    assert r["match"] is True and r["score"] >= 0.85


def test_name_word_order_ignored():
    r = compare_names.invoke({"name_a": "Acme Pvt Ltd", "name_b": "Ltd Acme Pvt"})
    assert r["match"] is True


def test_different_names_do_not_match():
    r = compare_names.invoke({"name_a": "Ravi Kumar", "name_b": "Zoya Enterprises"})
    assert r["match"] is False


# ---------- description ----------

def test_description_extra_words_do_not_sink_score():
    a = "invoice payment for order 5521"
    b = "invoice payment for order 5521 part payment"
    r = compare_description.invoke({"description_a": a, "description_b": b})
    assert r["match"] is True


# ---------- composite ----------

def test_composite_renormalizes_over_present_fields():
    from recon_copilot.tools.composite import composite_score

    full = composite_score({"reference": 1.0, "amount": 1.0, "date": 1.0,
                            "name": 1.0, "description": 1.0})
    partial = composite_score({"reference": 1.0, "amount": 1.0, "date": None,
                               "name": None, "description": None})
    assert full["score"] == 1.0
    assert partial["score"] == 1.0
    assert set(partial["used_fields"]) == {"reference", "amount"}
    assert "description" in partial["missing_fields"]
