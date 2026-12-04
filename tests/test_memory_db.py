"""Reviewer memory against a real database: only a reviewer writes it, from verified columns."""

import dataclasses
import itertools
import os
import time

import psycopg
import pytest

from recon import cli, db, evaluate, memory, runstate, synth, tools
from recon.agent import LineResult
from recon.policy import Verdict
from recon.redact import redact
from recon.score import Decision


@pytest.fixture(scope="module")
def conn():
    try:
        c = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    yield c
    c.close()


@pytest.fixture
def ds(conn):
    dataset = synth.generate(synth.SPECS[0])
    db.reset(conn, dataset)
    return dataset


@pytest.fixture
def scopes(conn):
    made = []

    def make(name):
        scope = memory.Scope("A", name)
        made.append(scope)
        return scope

    yield make
    for scope in made:
        memory.clear(conn, scope.business, scope.scope)


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def first_match(ds):
    return next(label for label in ds.labels if label.invoice_ids)


def queue_match(conn, ds, scope, run_id, label=None, memory_on=True):
    label = label or first_match(ds)
    between = (scope.business, scope.scope) if memory_on else None
    db.queue(
        conn,
        run_id,
        [(Decision(label.line_id, "match", label.invoice_ids), Verdict(False, "review"))],
        memory=between,
    )
    return conn.execute("SELECT id FROM queue.proposal WHERE run_id = %s", [run_id]).fetchone()[
        0
    ], label


def approve_match(conn, ds, scope, run_id, label=None, memory_on=True):
    pid, label = queue_match(conn, ds, scope, run_id, label, memory_on)
    return db.review(conn, pid, approve=True, actor="tester"), label


def escalate_line(conn, scope, line_id, cents, run_id) -> int:
    """Set a line's amount, queue it as an escalation with memory on, return its proposal id."""
    conn.execute("UPDATE ledger.bank_line SET amount_cents = %s WHERE id = %s", [cents, line_id])
    db.queue(
        conn,
        run_id,
        [(Decision(line_id, "escalate"), Verdict(False, "review"))],
        memory=(scope.business, scope.scope),
    )
    return conn.execute("SELECT id FROM queue.proposal WHERE run_id = %s", [run_id]).fetchone()[0]


def test_agent_reads_memory_but_cannot_write_or_delete_it(conn, ds):
    with db.as_role(conn, "recon_agent"):
        assert conn.execute("SELECT count(*) FROM memory.payer").fetchone()[0] >= 0
    statements = (
        "INSERT INTO memory.payer (business, scope, payee, contact_id, approvals, provenance)"
        " VALUES ('A', 'x', 'P', 'A-C001', 1, '[]')",
        "UPDATE memory.payer SET approvals = 1",
        "DELETE FROM memory.payer",
    )
    for statement in statements:
        with pytest.raises(psycopg.errors.InsufficientPrivilege), db.as_role(conn, "recon_agent"):
            conn.execute(statement)
    with pytest.raises(psycopg.errors.InsufficientPrivilege), db.as_role(conn, "recon_reviewer"):
        conn.execute("DELETE FROM memory.payer")
    # The reviewer may not change the payer or the contact of a row either, only its status,
    # approvals and provenance.
    for statement in (
        "UPDATE memory.payer SET payee = 'P'",
        "UPDATE memory.payer SET contact_id = 'A-C001'",
    ):
        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege),
            db.as_role(conn, "recon_reviewer"),
        ):
            conn.execute(statement)
    with db.as_role(conn, "recon_reviewer"):
        assert conn.execute("SELECT count(*) FROM memory.payer").fetchone()[0] >= 0


def test_an_approval_writes_one_row_from_verified_columns(conn, ds, scopes):
    scope = scopes("approval")
    outcome, label = approve_match(conn, ds, scope, "m1")
    assert outcome == "learned"
    (row,) = memory.rows(conn, "A", scope.scope)
    line = next(x for x in ds.lines if x.id == label.line_id)
    contact = next(x for x in ds.invoices if x.id == label.invoice_ids[0]).contact_id
    assert row.payee == synth.payee_descriptor(line.payee)
    assert row.contact_id == contact
    assert (row.approvals, row.status) == (1, "active")
    entry = row.provenance[-1]
    assert entry["role"] == "recon_reviewer"
    assert entry["actor"] == "tester"
    assert entry["action"] == "approved"
    assert entry["policy"] == "review"
    assert entry["line"] == label.line_id


def test_a_second_approval_strengthens_the_row(conn, ds, scopes):
    scope = scopes("strengthen")
    first, label = approve_match(conn, ds, scope, "m1")
    assert first == "learned"
    db.reset(conn, ds)
    second, _ = approve_match(conn, ds, scope, "m2", label)
    assert second == "strengthened"
    (row,) = memory.rows(conn, "A", scope.scope)
    assert row.approvals == 2
    assert [entry["action"] for entry in row.provenance] == ["approved", "approved"]


def test_memory_survives_reset_and_clear_removes_it(conn, ds, scopes):
    scope = scopes("survives")
    approve_match(conn, ds, scope, "m1")
    assert len(memory.rows(conn, "A", scope.scope)) == 1
    db.reset(conn, ds)
    assert len(memory.rows(conn, "A", scope.scope)) == 1
    assert memory.clear(conn, "A", scope.scope) == 1
    assert memory.rows(conn, "A", scope.scope) == []
    assert memory.clear(conn, "A", scope.scope) == 0


def test_nothing_is_written_without_memory(conn, ds, scopes):
    scope = scopes("no-memory")
    outcome, _ = approve_match(conn, ds, scope, "m1", memory_on=False)
    assert outcome is None
    assert memory.rows(conn, "A", scope.scope) == []


def test_nothing_is_written_for_an_auto_policy_proposal(conn, ds, scopes):
    scope = scopes("auto")
    label = first_match(ds)
    db.queue(
        conn,
        "m1",
        [(Decision(label.line_id, "match", label.invoice_ids), Verdict(True, "within policy"))],
        memory=(scope.business, scope.scope),
    )
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm1'").fetchone()
    assert db.review(conn, pid, approve=True, actor="tester") is None
    assert memory.rows(conn, "A", scope.scope) == []


def test_rejecting_a_memory_backed_proposal_revokes_its_row(conn, ds, scopes):
    scope = scopes("revoke")
    outcome, label = approve_match(conn, ds, scope, "m1")
    assert outcome == "learned"
    (row,) = memory.rows(conn, "A", scope.scope)
    db.reset(conn, ds)
    db.queue(
        conn,
        "m2",
        [
            (
                Decision(label.line_id, "match", label.invoice_ids, memory=row.id),
                Verdict(False, "review"),
            )
        ],
        memory=(scope.business, scope.scope),
    )
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm2'").fetchone()
    assert db.review(conn, pid, approve=False, note="wrong payer", actor="tester") == "revoked"
    (revoked,) = memory.rows(conn, "A", scope.scope)
    assert revoked.status == "revoked"
    assert revoked.provenance[-1]["action"] == "revoked"
    assert revoked.provenance[-1]["actor"] == "tester"

    other = next(x for x in ds.lines if x.id != label.line_id)
    db.queue(conn, "m3", [(Decision(other.id, "escalate"), Verdict(False, "review"))])
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm3'").fetchone()
    assert db.review(conn, pid, approve=False, actor="tester") is None
    (unchanged,) = memory.rows(conn, "A", scope.scope)
    assert unchanged.status == "revoked"
    assert len(unchanged.provenance) == 2

    db.reset(conn, ds)
    again, _ = approve_match(conn, ds, scope, "m4", label)
    assert again == "learned"
    (active,) = memory.rows(conn, "A", scope.scope)
    assert (active.status, active.approvals) == ("active", 1)


def test_a_proposal_with_memory_off_cannot_name_a_memory_row(conn, ds, scopes):
    scope = scopes("memory-off-row")
    outcome, label = approve_match(conn, ds, scope, "m1")
    assert outcome == "learned"
    (row,) = memory.rows(conn, "A", scope.scope)
    db.reset(conn, ds)
    with pytest.raises(psycopg.errors.CheckViolation):
        db.queue(
            conn,
            "m2",
            [
                (
                    Decision(label.line_id, "match", label.invoice_ids, memory=row.id),
                    Verdict(False, "review"),
                )
            ],
        )


def test_a_rejection_revokes_only_a_row_of_its_own_scope_payee_and_contact(conn, ds, scopes):
    scope = scopes("revoke-guard")
    other_scope = scopes("revoke-guard-other")
    outcome, label = approve_match(conn, ds, scope, "g1")
    assert outcome == "learned"
    (row,) = memory.rows(conn, "A", scope.scope)
    db.reset(conn, ds)

    def reject(run_id, line_id, invoice_ids, between):
        db.queue(
            conn,
            run_id,
            [
                (
                    Decision(line_id, "match", invoice_ids, memory=row.id),
                    Verdict(False, "review"),
                )
            ],
            memory=between,
        )
        (pid,) = conn.execute(
            "SELECT id FROM queue.proposal WHERE run_id = %s", [run_id]
        ).fetchone()
        return db.review(conn, pid, approve=False, actor="tester")

    # Another scope.
    assert (
        reject("g2", label.line_id, label.invoice_ids, (other_scope.business, other_scope.scope))
        is None
    )
    # The same scope, but the line payee normalizes to something else than the row's payee.
    conn.execute(
        "UPDATE ledger.bank_line SET payee = %s WHERE id = %s",
        ["ANOTHER PAYER", label.line_id],
    )
    assert reject("g3", label.line_id, label.invoice_ids, (scope.business, scope.scope)) is None
    # The same scope and payee, but the proposal invoices belong to another contact.
    db.reset(conn, ds)
    contact = next(x for x in ds.invoices if x.id == label.invoice_ids[0]).contact_id
    other_invoice = next(x for x in ds.invoices if x.contact_id != contact)
    assert reject("g4", label.line_id, [other_invoice.id], (scope.business, scope.scope)) is None

    (still,) = memory.rows(conn, "A", scope.scope)
    assert still.status == "active"
    assert len(still.provenance) == 1


def test_a_run_whose_business_differs_refuses_to_teach(conn, ds, scopes):
    scope = scopes("run-mismatch")
    run_id = f"mismatch-{time.time_ns()}"
    config = dataclasses.replace(
        evaluate.run_config(ds, "deepseek-flash", "on", "direct", "all", None, ""),
        business="B",
    )
    runstate.start(conn, run_id, config)
    try:
        outcome, _ = approve_match(conn, ds, scope, run_id)
        assert outcome == "refused: the proposal names another business than its run"
        assert count(conn, "ledger.allocation") == 1
        assert memory.rows(conn, "A", scope.scope) == []
    finally:
        conn.execute("DELETE FROM runstate.run WHERE run_id = %s", [run_id])


def test_resolve_settles_an_escalation_and_teaches_memory(conn, ds, scopes):
    scope = scopes("resolve")
    label = next(x for x in ds.labels if x.case == "split")
    db.queue(
        conn,
        "m1",
        [
            (
                Decision(label.line_id, "escalate", rationale="surname first"),
                Verdict(False, "review"),
            )
        ],
        memory=(scope.business, scope.scope),
    )
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm1'").fetchone()
    assert db.resolve(conn, pid, list(label.invoice_ids), note="checked", actor="tester") == (
        "learned"
    )
    audit = conn.execute(
        "SELECT decision, invoice_ids FROM audit.approval WHERE proposal_id = %s", [pid]
    ).fetchone()
    assert audit == ("resolved", list(label.invoice_ids))
    paid = conn.execute(
        "SELECT count(*) FROM ledger.invoice WHERE status = 'paid' AND id = ANY(%s)",
        [list(label.invoice_ids)],
    ).fetchone()[0]
    assert paid == count(conn, "ledger.allocation") == len(label.invoice_ids)
    (row,) = memory.rows(conn, "A", scope.scope)
    contact = next(x for x in ds.invoices if x.id == label.invoice_ids[0]).contact_id
    assert row.contact_id == contact
    assert row.provenance[-1]["action"] == "resolved"


def test_resolve_refuses_bad_invoices_and_writes_nothing(conn, ds, scopes):
    scope = scopes("resolve-refusals")
    line = next(x for x in ds.lines if x.id == "A-L0035")
    good = ("INV-1022", "INV-1085")

    def escalate(run_id):
        db.queue(
            conn,
            run_id,
            [(Decision(line.id, "escalate"), Verdict(False, "review"))],
            memory=(scope.business, scope.scope),
        )
        return conn.execute("SELECT id FROM queue.proposal WHERE run_id = %s", [run_id]).fetchone()[
            0
        ]

    amounts = {invoice.id: invoice.amount_cents for invoice in ds.invoices}
    wrong = next(
        pair
        for pair in itertools.combinations(sorted(amounts), 2)
        if amounts[pair[0]] + amounts[pair[1]] != line.amount_cents
    )
    cases = (
        (wrong, "add up"),
        (["INV-9999"], "no such invoice"),
        (["INV-1022", "INV-1022"], "named twice"),
        ((), "at least one invoice"),
    )
    for index, (ids, message) in enumerate(cases):
        pid = escalate(f"m{index}")
        with pytest.raises(ValueError, match=message):
            db.resolve(conn, pid, list(ids))
        assert count(conn, "audit.approval") == 0
        assert memory.rows(conn, "A", scope.scope) == []
        db.reset(conn, ds)

    small = next(x for x in ds.invoices if x.amount_cents < line.amount_cents)
    pid = escalate("m-over")
    with pytest.raises(ValueError, match="overpayment"):
        db.resolve(conn, pid, [small.id])
    assert count(conn, "audit.approval") == 0
    assert memory.rows(conn, "A", scope.scope) == []

    match = first_match(ds)
    db.queue(
        conn,
        "m-match",
        [(Decision(match.line_id, "match", match.invoice_ids), Verdict(False, "review"))],
    )
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm-match'").fetchone()
    with pytest.raises(ValueError, match="not an escalation"):
        db.resolve(conn, pid, list(good))
    assert count(conn, "audit.approval") == 0
    assert memory.rows(conn, "A", scope.scope) == []


def test_resolve_refuses_a_line_that_is_not_money_in(conn, ds, scopes):
    scope = scopes("money-out")
    invoice = next(x for x in ds.invoices if x.amount_cents > 2_500)
    for index, amount in enumerate((0, 1)):
        line_id = f"A-L900{index}"
        conn.execute(
            "INSERT INTO ledger.bank_line (id, posted, amount_cents, payee)"
            " VALUES (%s, %s, %s, 'OUTGOING')",
            [line_id, ds.lines[0].posted, amount],
        )
        between = (scope.business, scope.scope) if amount == 0 else None
        db.queue(
            conn,
            f"z{index}",
            [(Decision(line_id, "escalate"), Verdict(False, "review"))],
            memory=between,
        )
        (pid,) = conn.execute(
            "SELECT id FROM queue.proposal WHERE run_id = %s", [f"z{index}"]
        ).fetchone()
        if amount == 0:
            with pytest.raises(ValueError, match="money out"):
                db.resolve(conn, pid, [invoice.id])
        else:
            assert db.resolve(conn, pid, [invoice.id]) is None
    allocated = conn.execute(
        "SELECT amount_cents FROM ledger.allocation WHERE bank_line_id = 'A-L9001'"
    ).fetchone()[0]
    assert allocated == 1
    assert count(conn, "audit.approval") == 1
    assert memory.rows(conn, "A", scope.scope) == []


def test_resolve_with_two_contacts_posts_but_teaches_nothing(conn, ds, scopes):
    scope = scopes("two-contacts")
    ids = ["INV-1009", "INV-1172"]  # A-C039 and A-C041, together A-L0006
    db.queue(
        conn,
        "m1",
        [(Decision("A-L0006", "escalate"), Verdict(False, "review"))],
        memory=(scope.business, scope.scope),
    )
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm1'").fetchone()
    assert db.resolve(conn, pid, ids, actor="tester") is None
    assert count(conn, "ledger.allocation") == 2
    assert memory.rows(conn, "A", scope.scope) == []


def test_approving_an_escalation_still_has_nothing_to_post(conn, ds, scopes):
    scopes("approve-escalation")
    db.queue(conn, "m1", [(Decision(ds.lines[0].id, "escalate"), Verdict(False, "review"))])
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm1'").fetchone()
    with pytest.raises(ValueError, match="nothing to post"):
        db.review(conn, pid, approve=True)
    assert count(conn, "audit.approval") == 0


@pytest.mark.parametrize(
    ("payee", "normalized_is_clean"),
    [
        ("jane.doe@example.co.nz", True),
        ("+64 21 555 0199", True),
        ("MR T WILLIAMS 0215550199", True),
        ("SMITH J 02-0123-0456789-000", True),
        ("021 555 0199", False),
    ],
)
def test_a_payee_with_personal_data_is_refused(conn, ds, scopes, payee, normalized_is_clean):
    scope = scopes("redacted")
    label = first_match(ds)
    conn.execute(
        "UPDATE ledger.bank_line SET payee = %s WHERE id = %s",
        [payee, label.line_id],
    )
    # The four payees whose normalized form hides the value prove the raw check refuses them.
    normalized = synth.payee_descriptor(payee)
    assert (redact(normalized) == normalized) is normalized_is_clean
    outcome, _ = approve_match(conn, ds, scope, "m1")
    assert outcome == "refused: the payee matches a redaction pattern"
    assert count(conn, "ledger.allocation") == 1
    assert memory.rows(conn, "A", scope.scope) == []


def test_the_resolve_limit_matches_the_verifier():
    assert db.RESOLVE_MAX_INVOICES == tools.MAX_INVOICES_PER_MATCH


def test_runstate_keeps_the_memory_row():
    result = LineResult(decision=Decision("A-L0001", "match", ("INV-1001",), memory=7))
    assert runstate.from_json(runstate.to_json(result)).decision.memory == 7


def test_cli_memory_list_revoke_and_clear(conn, ds, scopes, capsys):
    scope = scopes("cli-memory")
    approve_match(conn, ds, scope, "m1")
    (row,) = memory.rows(conn, "A", scope.scope)
    cli.main(["memory", "list", "--business", "A", "--scope", scope.scope])
    assert f"#{row.id} A" in capsys.readouterr().out
    cli.main(["memory", "revoke", str(row.id), "--note", "by hand"])
    (revoked,) = memory.rows(conn, "A", scope.scope)
    assert revoked.status == "revoked"
    with pytest.raises(SystemExit):
        cli.main(["memory", "clear", "--business", "A"])
    cli.main(["memory", "clear", "--business", "A", "--scope", scope.scope])
    assert memory.rows(conn, "A", scope.scope) == []


def test_cli_review_resolve_end_to_end(conn, ds, scopes, capsys):
    scope = scopes("cli-resolve")
    label = next(x for x in ds.labels if x.case == "exact")
    db.queue(
        conn,
        "m1",
        [(Decision(label.line_id, "escalate"), Verdict(False, "review"))],
        memory=(scope.business, scope.scope),
    )
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm1'").fetchone()
    cli.main(
        [
            "review",
            "resolve",
            str(pid),
            "--invoices",
            ",".join(label.invoice_ids),
            "--note",
            "checked remittance",
        ]
    )
    out = capsys.readouterr().out
    assert f"proposal {pid} resolved" in out
    assert "memory: learned" in out
    decision = conn.execute(
        "SELECT decision FROM audit.approval WHERE proposal_id = %s", [pid]
    ).fetchone()[0]
    assert decision == "resolved"
    assert len(memory.rows(conn, "A", scope.scope)) == 1


def test_cli_review_prints_nothing_for_a_refused_decision(conn, ds, scopes, capsys):
    scopes("cli-refused")
    db.queue(conn, "m1", [(Decision(ds.lines[0].id, "escalate"), Verdict(False, "review"))])
    (pid,) = conn.execute("SELECT id FROM queue.proposal WHERE run_id = 'm1'").fetchone()
    with pytest.raises(ValueError, match="no such invoice"):
        cli.main(["review", "resolve", str(pid), "--invoices", "NO-SUCH-INVOICE"])
    with pytest.raises(ValueError, match="nothing to post"):
        cli.main(["review", "approve", str(pid)])
    assert capsys.readouterr().out == ""
    assert count(conn, "audit.approval") == 0


def test_resolve_counts_what_a_part_paid_invoice_still_owes(conn, ds, scopes):
    """An invoice already part paid owes only its balance; a larger line is an overpayment."""
    scope = scopes("resolve-balance")
    partial = next(label for label in ds.labels if label.case == "partial")
    approve_match(conn, ds, scope, "balance-part", label=partial, memory_on=False)
    (invoice_id,) = partial.invoice_ids
    amount = next(i.amount_cents for i in ds.invoices if i.id == invoice_id)
    paid = next(x.amount_cents for x in ds.lines if x.id == partial.line_id)
    owed = amount - paid
    others = [
        label.line_id
        for label in ds.labels
        if label.case == "no_match" and label.line_id != partial.line_id
    ]

    over = escalate_line(conn, scope, others[0], owed + 1, "balance-over")
    with pytest.raises(ValueError, match="overpayment"):
        db.resolve(conn, over, [invoice_id])
    exact = escalate_line(conn, scope, others[1], owed, "balance-exact")
    assert db.resolve(conn, exact, [invoice_id], actor="tester") == "learned"
    status = conn.execute(
        "SELECT status FROM ledger.invoice WHERE id = %s", [invoice_id]
    ).fetchone()[0]
    assert status == "paid"


def test_a_split_resolve_counts_what_a_part_paid_invoice_still_owes(conn, ds, scopes):
    """A split resolve shares the line by what each invoice still owes, not by face amount."""
    scope = scopes("resolve-split-balance")
    partial = next(label for label in ds.labels if label.case == "partial")
    approve_match(conn, ds, scope, "split-balance-part", label=partial, memory_on=False)
    (first_invoice,) = partial.invoice_ids
    first_face = next(i.amount_cents for i in ds.invoices if i.id == first_invoice)
    paid = next(x.amount_cents for x in ds.lines if x.id == partial.line_id)
    owed = first_face - paid

    exact = next(label for label in ds.labels if label.case == "exact")
    (second_invoice,) = exact.invoice_ids
    assert second_invoice != first_invoice
    second_face = next(i.amount_cents for i in ds.invoices if i.id == second_invoice)
    statuses = dict(
        conn.execute(
            "SELECT id, status FROM ledger.invoice WHERE id = ANY(%s)",
            [[first_invoice, second_invoice]],
        ).fetchall()
    )
    assert statuses == {first_invoice: "open", second_invoice: "open"}

    no_matches = [label.line_id for label in ds.labels if label.case == "no_match"]
    faces = escalate_line(
        conn, scope, no_matches[0], first_face + second_face, "split-balance-faces"
    )
    with pytest.raises(ValueError, match="add up"):
        db.resolve(conn, faces, [first_invoice, second_invoice])

    owes = escalate_line(conn, scope, no_matches[1], owed + second_face, "split-balance-owed")
    db.resolve(conn, owes, [first_invoice, second_invoice], actor="tester")
    posted = dict(
        conn.execute(
            "SELECT invoice_id, amount_cents FROM ledger.allocation WHERE bank_line_id = %s",
            [no_matches[1]],
        ).fetchall()
    )
    assert posted == {first_invoice: owed, second_invoice: second_face}
    settled = dict(
        conn.execute(
            "SELECT id, status FROM ledger.invoice WHERE id = ANY(%s)",
            [[first_invoice, second_invoice]],
        ).fetchall()
    )
    assert settled == {first_invoice: "paid", second_invoice: "paid"}


def test_resolve_accepts_the_most_invoices_a_payment_can_settle(conn, ds, scopes):
    scope = scopes("max-invoices")
    label = next(
        (
            x
            for x in ds.labels
            if x.case == "split" and len(x.invoice_ids) == db.RESOLVE_MAX_INVOICES
        ),
        None,
    )
    assert label is not None
    line_cents = next(x.amount_cents for x in ds.lines if x.id == label.line_id)
    pid = escalate_line(conn, scope, label.line_id, line_cents, "max-invoices")
    assert db.resolve(conn, pid, list(label.invoice_ids), actor="tester") == "learned"
    statuses = conn.execute(
        "SELECT status FROM ledger.invoice WHERE id = ANY(%s)", [list(label.invoice_ids)]
    ).fetchall()
    assert [status for (status,) in statuses] == ["paid"] * len(label.invoice_ids)


def test_a_line_within_the_fee_tolerance_settles_the_invoice(conn, ds, scopes):
    scope = scopes("fee-tolerance")
    exacts = [x for x in ds.labels if x.case == "exact"]
    no_matches = [x for x in ds.labels if x.case == "no_match"]
    amounts = {invoice.id: invoice.amount_cents for invoice in ds.invoices}

    first, second = exacts[0], exacts[1]
    (first_invoice,) = first.invoice_ids
    pid = escalate_line(
        conn,
        scope,
        no_matches[0].line_id,
        amounts[first_invoice] - synth.FEE_TOLERANCE_CENTS,
        "tolerance-exact",
    )
    assert db.resolve(conn, pid, [first_invoice], actor="tester") == "learned"
    status = conn.execute(
        "SELECT status FROM ledger.invoice WHERE id = %s", [first_invoice]
    ).fetchone()[0]
    assert status == "paid"

    (second_invoice,) = second.invoice_ids
    pid = escalate_line(
        conn,
        scope,
        no_matches[1].line_id,
        amounts[second_invoice] - synth.FEE_TOLERANCE_CENTS - 1,
        "tolerance-part",
    )
    outcome = db.resolve(conn, pid, [second_invoice], actor="tester")
    assert outcome in ("learned", "strengthened")
    status = conn.execute(
        "SELECT status FROM ledger.invoice WHERE id = %s", [second_invoice]
    ).fetchone()[0]
    assert status == "open"


def test_cli_review_list_approve_and_reject(conn, ds, scopes, capsys):
    scope = scopes("cli-review")
    run_id = "cli-review"
    match = next(x for x in ds.labels if x.case == "exact")
    escalated = next(x for x in ds.labels if x.case == "no_match")
    db.queue(
        conn,
        run_id,
        [
            (Decision(match.line_id, "match", match.invoice_ids), Verdict(False, "review")),
            (Decision(escalated.line_id, "escalate"), Verdict(False, "review")),
        ],
        memory=(scope.business, scope.scope),
    )
    ids = {
        line_id: pid
        for pid, line_id in conn.execute(
            "SELECT id, bank_line_id FROM queue.proposal WHERE run_id = %s", [run_id]
        )
    }
    amounts = {
        line_id: cents
        for line_id, cents in conn.execute(
            "SELECT id, amount_cents FROM ledger.bank_line WHERE id = ANY(%s)",
            [[match.line_id, escalated.line_id]],
        )
    }
    match_id, escalation_id = ids[match.line_id], ids[escalated.line_id]

    cli.main(["review", "list", "--run", run_id])
    out = capsys.readouterr().out
    assert f"#{match_id} {match.line_id} {amounts[match.line_id] / 100:>10,.2f}" in out
    assert f"#{escalation_id} {escalated.line_id} {amounts[escalated.line_id] / 100:>10,.2f}" in out
    assert ",".join(match.invoice_ids) in out
    assert any(line.endswith(" -") for line in out.splitlines())
    assert out.count("policy: ") == 2

    cli.main(["review", "approve", str(match_id)])
    approved = capsys.readouterr().out
    assert f"proposal {match_id} approved" in approved
    assert "memory: learned" in approved

    cli.main(["review", "reject", str(escalation_id)])
    rejected = capsys.readouterr().out
    assert f"proposal {escalation_id} rejected" in rejected
    assert "memory:" not in rejected

    decisions = conn.execute("SELECT decision FROM audit.approval ORDER BY id").fetchall()
    assert [decision for (decision,) in decisions] == ["approved", "rejected"]


@pytest.mark.parametrize(
    "argv",
    [
        ["review", "resolve", "5"],
        ["memory"],
        ["memory", "clear", "--all"],
    ],
)
def test_cli_refuses_missing_arguments(argv):
    with pytest.raises(SystemExit):
        cli.main(argv)
