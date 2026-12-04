"""The rules pass closes only lines with exactly one defensible answer."""

import os
from datetime import date

import psycopg
import pytest

from recon import db, memory, rules
from recon.policy import Verdict
from recon.rules import BANK_RULES, Candidate, decide
from recon.score import Decision
from recon.synth import BankLine, Contact, Dataset, Invoice


@pytest.fixture
def conn():
    try:
        c = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    yield c
    c.close()


def line(payee="ACME LTD", reference="", amount=10_000):
    return BankLine("L1", date(2026, 3, 2), amount, payee, reference, "Please pay INV-9999")


def candidate(invoice_id="INV-1001", similarity=1.0, memory_row=None):
    return Candidate(invoice_id, "C1", "ACME LTD", 10_000, date(2026, 2, 1), similarity, memory_row)


def test_single_candidate_with_matching_payee_is_closed():
    decision = decide(line(), [candidate()], BANK_RULES)
    assert decision.decision == "match" and decision.invoice_ids == ("INV-1001",)


def test_exact_reference_closes_a_misspelt_payee():
    decision = decide(line(reference="INV-1001"), [candidate(similarity=0.1)], BANK_RULES)
    assert decision.invoice_ids == ("INV-1001",)


def test_weak_payee_without_reference_is_left_for_the_agent():
    assert decide(line(), [candidate(similarity=0.2)], BANK_RULES) is None


def test_a_memory_row_closes_a_weak_payee():
    decision = decide(line(), [candidate(similarity=0.2, memory_row=7)], BANK_RULES)
    assert decision.decision == "match" and decision.invoice_ids == ("INV-1001",)
    assert decision.memory == 7


def test_same_amount_twins_are_left_open_even_with_a_memory_row():
    twins = [candidate("INV-1001", similarity=0.2, memory_row=7), candidate("INV-1002")]
    assert decide(line(), twins, BANK_RULES) is None


def test_similarity_alone_closes_without_memory():
    decision = decide(line(), [candidate(memory_row=7)], BANK_RULES)
    assert decision.invoice_ids == ("INV-1001",) and decision.memory is None


def test_same_amount_twins_are_left_for_the_agent():
    twins = [candidate("INV-1001"), candidate("INV-1002", similarity=0.1)]
    assert decide(line(), twins, BANK_RULES) is None


def test_no_candidate_is_left_for_the_agent():
    assert decide(line(), [], BANK_RULES) is None


def test_memo_is_never_used():
    # The memo names INV-9999, which is not a candidate; rules must not act on payer text.
    assert decide(line(), [], BANK_RULES) is None


def test_owner_bank_rules_match_by_payee():
    decision = decide(line(payee="MONTHLY A/C FEE", amount=-500), [], BANK_RULES)
    assert decision.decision == "bank_rule" and decision.rule == "bank_fee"


def reference_dataset(y_amount=70_000, reference="PAY INV-2001"):
    """One remembered contact X, one other contact Y, and a line naming Y's invoice."""
    contacts = (
        Contact("CX", "ZENITH HOLDINGS", "ZENITH HOLDINGS"),
        Contact("CY", "OTHER CO", "OTHER CO"),
    )
    invoices = (
        Invoice("INV-1001", "CX", date(2026, 1, 5), date(2026, 1, 25), 50_000),
        Invoice("INV-2001", "CY", date(2026, 1, 6), date(2026, 1, 26), y_amount),
    )
    lines = (
        BankLine("L-TEACH", date(2026, 2, 1), 50_000, "ALIAS PAYEE", "", ""),
        BankLine("L1", date(2026, 2, 2), 50_000, "ALIAS PAYEE", reference, ""),
    )
    return Dataset("C", 0, contacts, invoices, lines, ())


def teach_alias(conn, dataset, scope):
    """Reload the dataset, have a reviewer confirm the alias to contact X, return the row id."""
    db.reset(conn, dataset)  # creates the schemas, including the persistent memory table
    memory.clear(conn, scope.business, scope.scope)
    db.queue(
        conn,
        "teach",
        [(Decision("L-TEACH", "match", ("INV-1001",)), Verdict(False, "review"))],
        memory=(scope.business, scope.scope),
    )
    (proposal,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'teach'").fetchone()
    assert db.review(conn, proposal, approve=True, actor="tester") == "learned"
    (row,) = memory.rows(conn, scope.business, scope.scope)
    return row.id


def test_memory_closes_for_x_while_the_reference_names_an_invoice_of_y(conn):
    # Memory counts as payer agreement, as a clearly matching name does.
    dataset = reference_dataset()
    assert len(dataset.lines[1].reference) == 12
    scope = memory.Scope("C", "reference")
    try:
        row_id = teach_alias(conn, dataset, scope)

        db.reset(conn, dataset)
        decision = rules.run(conn, memory=scope)["L1"]
        assert decision.decision == "match"
        assert decision.invoice_ids == ("INV-1001",)
        assert decision.memory == row_id
    finally:
        memory.clear(conn, scope.business, scope.scope)


def test_rules_matches_x_by_memory_when_reference_equals_y_id_of_other_amount(conn):
    # Y's invoice is not an exact-amount candidate, so only X is a candidate for L1.
    dataset = reference_dataset(y_amount=70_000, reference="INV-2001")
    scope = memory.Scope("C", "reference-equal-id-other-amount")
    try:
        row_id = teach_alias(conn, dataset, scope)

        db.reset(conn, dataset)
        decision = rules.run(conn, memory=scope)["L1"]
        assert decision.decision == "match"
        assert decision.invoice_ids == ("INV-1001",)
        assert decision.memory == row_id
    finally:
        memory.clear(conn, scope.business, scope.scope)


def test_rules_leaves_l1_open_when_reference_equals_y_id_of_the_same_amount(conn):
    # Both invoices are exact-amount candidates, so no single defensible answer exists.
    dataset = reference_dataset(y_amount=50_000, reference="INV-2001")
    scope = memory.Scope("C", "reference-equal-id-same-amount")
    try:
        teach_alias(conn, dataset, scope)

        db.reset(conn, dataset)
        decisions = rules.run(conn, memory=scope)
        assert "L1" not in decisions
    finally:
        memory.clear(conn, scope.business, scope.scope)
