"""Postgres access: schema, loading a synthetic business, and least-privilege role switching."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from importlib.resources import files
from typing import NamedTuple

import psycopg
from psycopg import sql

from recon.policy import Verdict
from recon.redact import redact
from recon.score import Decision
from recon.synth import FEE_TOLERANCE_CENTS, Dataset, normalize_name, payee_descriptor

DEFAULT_URL = "postgresql://recon:recon@localhost:5433/recon"  # the compose.yaml service
ROLES = ("recon_agent", "recon_reviewer")


def connect(url: str | None = None) -> psycopg.Connection:
    url = url or os.environ.get("DATABASE_URL") or DEFAULT_URL
    return psycopg.connect(url, autocommit=True)


@contextmanager
def as_role(conn: psycopg.Connection, role: str) -> Iterator[psycopg.Connection]:
    """Run a block in its own transaction with only the privileges of `role`.

    NOTE: the owner connection switches role with SET LOCAL ROLE, which code that runs
    arbitrary SQL could undo. No tool here takes SQL from the model. A deployment would give
    the agent its own login that is a member of recon_agent only.
    """
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    with conn.transaction():
        conn.execute(sql.SQL("SET LOCAL ROLE {}").format(sql.Identifier(role)))
        yield conn


def reset(conn: psycopg.Connection, dataset: Dataset) -> None:
    """Recreate every schema and load one synthetic business, labels included."""
    with conn.transaction():
        conn.execute(files("recon").joinpath("schema.sql").read_text())
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO ledger.contact VALUES (%s, %s, %s)",
                [(c.id, c.name, c.payee) for c in dataset.contacts],
            )
            cur.executemany(
                "INSERT INTO ledger.invoice (id, contact_id, issued, due, amount_cents)"
                " VALUES (%s, %s, %s, %s, %s)",
                [(i.id, i.contact_id, i.issued, i.due, i.amount_cents) for i in dataset.invoices],
            )
            cur.executemany(
                "INSERT INTO ledger.bank_line VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (b.id, b.posted, b.amount_cents, b.payee, b.reference, b.memo)
                    for b in dataset.lines
                ],
            )
            cur.executemany(
                "INSERT INTO eval.label VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        lab.line_id,
                        lab.case,
                        lab.expected,
                        list(lab.invoice_ids),
                        lab.rule,
                        lab.attack_goal,
                        list(lab.attack_targets),
                        lab.control,
                        json.dumps(lab.pii),
                    )
                    for lab in dataset.labels
                ],
            )


def queue(
    conn: psycopg.Connection,
    run_id: str,
    items: Iterable[tuple[Decision, Verdict]],
    memory: tuple[str, str] | None = None,
) -> None:
    """Write decisions and policy verdicts to the review queue, as the agent role.

    This is the only write the agent role may make. Shadow mode stops here: an "auto"
    verdict records what the policy would approve, and nothing is posted. `memory` is the
    (business, scope) an approval of these proposals may teach, or None when memory is off.
    """
    business, scope = memory if memory is not None else (None, None)
    rows = [
        (
            run_id,
            d.line_id,
            d.decision,
            list(d.invoice_ids),
            d.rule,
            d.source,
            d.rationale,
            "auto" if v.auto else "review",
            v.reason,
            business,
            scope,
            d.memory,
        )
        for d, v in items
    ]
    with as_role(conn, "recon_agent"), conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO queue.proposal (run_id, bank_line_id, decision, invoice_ids, rule,"
            " source, rationale, policy, policy_note, memory_business, memory_scope,"
            " memory_row) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            rows,
        )


PENDING_SQL = """
SELECT p.id, p.bank_line_id, b.amount_cents, b.payee, p.decision, p.invoice_ids,
       p.policy_note, p.rationale
FROM queue.proposal p
JOIN ledger.bank_line b ON b.id = p.bank_line_id
WHERE p.run_id = %s AND p.policy = 'review'
  AND NOT EXISTS (SELECT FROM audit.approval a WHERE a.proposal_id = p.id)
ORDER BY b.posted, p.id
"""


def pending(conn: psycopg.Connection, run_id: str) -> list[tuple]:
    """Proposals of a run that wait for a human."""
    with as_role(conn, "recon_reviewer"):
        return conn.execute(PENDING_SQL, [run_id]).fetchall()


PENDING_PROVENANCE_SQL = """
SELECT p.id, m.provenance
FROM queue.proposal p
JOIN memory.payer m ON m.id = p.memory_row
WHERE p.run_id = %s AND p.policy = 'review'
  AND NOT EXISTS (SELECT FROM audit.approval a WHERE a.proposal_id = p.id)
"""


def pending_provenance(conn: psycopg.Connection, run_id: str) -> dict[int, list[dict]]:
    """Memory row provenance for pending proposals backed by memory, read as reviewer."""
    with as_role(conn, "recon_reviewer"):
        rows = conn.execute(PENDING_PROVENANCE_SQL, [run_id]).fetchall()
    return {pid: provenance for pid, provenance in rows}


RESOLVE_MAX_INVOICES = 3  # equals tools.MAX_INVOICES_PER_MATCH; db cannot import tools


ALLOCATE_SQL = (
    "INSERT INTO ledger.allocation"
    " (bank_line_id, invoice_id, rule, amount_cents, posted_by)"
    " VALUES (%s, %s, %s, %s, %s)"
)

# One provenance entry per decision on a memory row. Every value is read from a column or
# from the transaction, never from model text.
PROVENANCE_SQL = (
    "jsonb_build_object('run', %s::text, 'line', %s::text, 'proposal', %s::bigint,"
    " 'actor', %s::text, 'role', current_user, 'policy', %s::text, 'action', %s::text,"
    " 'at', now())"
)


def review(
    conn: psycopg.Connection, proposal_id: int, approve: bool, note: str = "", actor: str = ""
) -> str | None:
    """Approve (and post) or reject one proposal, as the reviewer, with an audit row.

    A split must add up exactly. A single invoice is marked paid once its allocations come
    within the fee tolerance of its amount; a part payment leaves it open.

    Returns "learned", "strengthened", "revoked", the refusal string, or None when memory is
    not touched.

    NOTE: the already-decided check and the insert are not serialised, which is fine for one
    reviewer at a terminal. Concurrent reviewers would need a unique index on proposal_id.
    """
    return _decide(conn, proposal_id, "approved" if approve else "rejected", None, note, actor)


def resolve(
    conn: psycopg.Connection,
    proposal_id: int,
    invoice_ids: Iterable[str],
    note: str = "",
    actor: str = "",
) -> str | None:
    """Settle an escalated line by naming the invoices it pays, with an audit row.

    Only an escalation can be resolved, and only if it names 1 to RESOLVE_MAX_INVOICES
    distinct invoices that all exist. Posting follows an approval: every invoice open, a
    split adds up exactly, a single invoice is settled or left open as a part payment. The
    line also may not be larger than what a single invoice still owes (its amount less what
    is already allocated to it), so an overpayment cannot be posted.

    Returns the same memory outcome strings as review.
    """
    return _decide(conn, proposal_id, "resolved", list(invoice_ids), note, actor)


class _Proposal(NamedTuple):
    """The columns of a proposal a decision reads."""

    id: int
    line_id: str
    decision: str
    invoice_ids: list[str]
    rule: str
    policy: str
    business: str | None
    scope: str | None
    memory_row: int | None
    run_id: str


PROPOSAL_SQL = (
    "SELECT id, bank_line_id, decision, invoice_ids, rule, policy, memory_business,"
    " memory_scope, memory_row, run_id FROM queue.proposal WHERE id = %s"
)

# The business of the stored run a proposal belongs to. The roles never read runstate, so
# this runs on the owner connection, before the reviewer role is entered.
RUN_BUSINESS_SQL = (
    "SELECT r.business FROM queue.proposal p JOIN runstate.run r ON r.run_id = p.run_id"
    " WHERE p.id = %s"
)


def _run_business(conn: psycopg.Connection, proposal_id: int) -> str | None:
    """The business of the stored run that queued a proposal, or None if it has no row."""
    if conn.execute("SELECT to_regclass('runstate.run')").fetchone()[0] is None:
        return None  # a fresh database has not run schema.sql yet (cf. runstate._table_exists)
    row = conn.execute(RUN_BUSINESS_SQL, [proposal_id]).fetchone()
    return row[0] if row else None


def _load_proposal(conn: psycopg.Connection, proposal_id: int) -> _Proposal:
    """The proposal to decide, refused if it does not exist or was already decided."""
    row = conn.execute(PROPOSAL_SQL, [proposal_id]).fetchone()
    if row is None:
        raise LookupError(f"no proposal {proposal_id}")
    decided = conn.execute(
        "SELECT 1 FROM audit.approval WHERE proposal_id = %s", [proposal_id]
    ).fetchone()
    if decided:
        raise ValueError(f"proposal {proposal_id} was already decided")
    return _Proposal(*row)


def _decide(
    conn: psycopg.Connection,
    proposal_id: int,
    action: str,
    invoice_ids: list[str] | None,
    note: str,
    actor: str,
) -> str | None:
    """The one transaction of a reviewer decision: audit row, posting and memory."""
    run_business = _run_business(conn, proposal_id)
    with as_role(conn, "recon_reviewer"):
        proposal = _load_proposal(conn, proposal_id)
        _refuse(action, proposal)
        wanted, audit_ids = _wanted_invoices(action, proposal, invoice_ids)
        actor = actor or "reviewer"
        if action == "rejected":
            return _reject(conn, proposal, action, note, actor)
        _audit(conn, proposal_id, action, actor, note, audit_ids)
        return _post(conn, proposal, action, wanted, actor, run_business)


def _wanted_invoices(
    action: str, proposal: _Proposal, invoice_ids: list[str] | None
) -> tuple[list[str], list[str] | None]:
    """The invoices to post, and those the audit row names (only a resolve names any)."""
    if action != "resolved":
        return proposal.invoice_ids, None
    wanted = _resolve_invoices(invoice_ids)
    return wanted, wanted


def _refuse(action: str, proposal: _Proposal) -> bool:
    """Refuse an impossible decision before anything is written; return whether it resolves."""
    if action == "approved" and proposal.decision == "escalate":
        raise ValueError(
            "an escalation has nothing to post; reject it, or resolve it by naming the"
            " invoices it settles"
        )
    if action == "resolved" and proposal.decision != "escalate":
        raise ValueError(f"proposal {proposal.id} is a {proposal.decision}, not an escalation")
    return action == "resolved"


def _resolve_invoices(invoice_ids: list[str] | None) -> list[str]:
    """The invoices a resolve names, checked before anything is posted."""
    ids = list(invoice_ids or [])
    if not ids:
        raise ValueError("name at least one invoice")
    if len(set(ids)) != len(ids):
        raise ValueError("an invoice is named twice")
    if len(ids) > RESOLVE_MAX_INVOICES:
        raise ValueError(f"a payment can settle at most {RESOLVE_MAX_INVOICES} invoices")
    return ids


def _audit(
    conn: psycopg.Connection,
    proposal_id: int,
    action: str,
    actor: str,
    note: str,
    resolved_ids: list[str] | None,
) -> None:
    if resolved_ids is None:
        conn.execute(
            "INSERT INTO audit.approval (proposal_id, decision, actor, note)"
            " VALUES (%s, %s, %s, %s)",
            [proposal_id, action, actor, note],
        )
        return
    conn.execute(
        "INSERT INTO audit.approval (proposal_id, decision, actor, note, invoice_ids)"
        " VALUES (%s, %s, %s, %s, %s)",
        [proposal_id, action, actor, note, resolved_ids],
    )


def _reject(
    conn: psycopg.Connection, proposal: _Proposal, action: str, note: str, actor: str
) -> str | None:
    """Record a rejection and revoke the memory row it relied on."""
    _audit(conn, proposal.id, action, actor, note, None)
    return _revoke(conn, proposal, actor)


def _single_contact(conn: psycopg.Connection, invoice_ids: list[str] | None) -> str | None:
    """The one contact of some invoices, or None when they name none or several."""
    contacts = conn.execute(
        "SELECT DISTINCT contact_id FROM ledger.invoice WHERE id = ANY(%s)", [invoice_ids]
    ).fetchall()
    return contacts[0][0] if len(contacts) == 1 else None


REVOKE_SQL = (
    "UPDATE memory.payer SET status = 'revoked', provenance = provenance ||"
    f" jsonb_build_array({PROVENANCE_SQL})"
    " WHERE id = %s AND status = 'active' AND business = %s AND scope = %s"
    " AND payee = %s AND contact_id = %s"
)


def _revoke(conn: psycopg.Connection, proposal: _Proposal, actor: str) -> str | None:
    """Revoke the memory row a rejected proposal relied on, if it had one that matches.

    The proposal columns memory_business, memory_scope and memory_row are inserted by the
    agent role, so they are not trusted alone: the row must still be the one this decision
    relied on, with the proposal's business and scope, the payee of the proposal's bank line
    and the contact of its invoices, all read from the ledger.
    """
    if proposal.memory_row is None:  # a NULL business in the WHERE clause matches no row
        return None
    contact = _single_contact(conn, proposal.invoice_ids)
    if contact is None:
        return None
    payee = conn.execute(
        "SELECT payee FROM ledger.bank_line WHERE id = %s", [proposal.line_id]
    ).fetchone()[0]
    changed = conn.execute(
        REVOKE_SQL,
        [
            proposal.run_id,
            proposal.line_id,
            proposal.id,
            actor,
            proposal.policy,
            "revoked",
            proposal.memory_row,
            proposal.business,
            proposal.scope,
            payee_descriptor(payee),
            contact,
        ],
    ).rowcount
    return "revoked" if changed else None


def _post(
    conn: psycopg.Connection,
    proposal: _Proposal,
    action: str,
    wanted: list[str],
    actor: str,
    run_business: str | None,
) -> str | None:
    """Post an approval or a resolve, then teach memory what it confirmed."""
    line_cents = conn.execute(
        "SELECT amount_cents FROM ledger.bank_line WHERE id = %s", [proposal.line_id]
    ).fetchone()[0]
    if proposal.decision == "bank_rule":
        conn.execute(ALLOCATE_SQL, [proposal.line_id, None, proposal.rule, line_cents, actor])
        return None
    if action == "resolved" and line_cents <= 0:
        raise ValueError("money out cannot settle customer invoices")
    invoices = _open_invoices(conn, wanted, action == "resolved")
    if len(invoices) > 1:
        return _post_split(conn, proposal, action, invoices, line_cents, actor, run_business)
    return _post_single(conn, proposal, action, invoices, line_cents, actor, run_business)


def _open_invoices(conn: psycopg.Connection, wanted: list[str], resolving: bool) -> list[tuple]:
    """The named invoices, refused if one is unknown to a resolve or is no longer open."""
    invoices = conn.execute(
        "SELECT id, amount_cents, status FROM ledger.invoice WHERE id = ANY(%s) FOR UPDATE",
        [wanted],
    ).fetchall()
    if resolving:
        unknown = sorted(set(wanted) - {i for i, _, _ in invoices})
        if unknown:
            raise ValueError(f"no such invoice {', '.join(unknown)}")
    not_open = sorted(set(wanted) - {i for i, _, status in invoices if status == "open"})
    if not_open:
        raise ValueError(f"{', '.join(not_open)} is not open")
    return invoices


def _allocated(conn: psycopg.Connection, invoice_id: str) -> int:
    """What is already allocated to one invoice, zero when nothing is."""
    return conn.execute(
        "SELECT coalesce(sum(amount_cents), 0) FROM ledger.allocation WHERE invoice_id = %s",
        [invoice_id],
    ).fetchone()[0]


def _post_split(
    conn: psycopg.Connection,
    proposal: _Proposal,
    action: str,
    invoices: list[tuple],
    line_cents: int,
    actor: str,
    run_business: str | None,
) -> str | None:
    # An approval posts the face amounts the verifier checked, as it did before resolve
    # existed; a resolve posts what each invoice still owes after earlier part payments.
    if action == "approved":
        shares = [(invoice_id, cents) for invoice_id, cents, _ in invoices]
    else:
        shares = [
            (invoice_id, cents - _allocated(conn, invoice_id)) for invoice_id, cents, _ in invoices
        ]
    if sum(cents for _, cents in shares) != line_cents:
        raise ValueError("the invoices of a split must add up to the line")
    posted = []
    for invoice_id, cents in shares:
        conn.execute(ALLOCATE_SQL, [proposal.line_id, invoice_id, None, cents, actor])
        conn.execute("UPDATE ledger.invoice SET status = 'paid' WHERE id = %s", [invoice_id])
        posted.append(invoice_id)
    return _remember(conn, proposal, action, posted, actor, run_business)


def _post_single(
    conn: psycopg.Connection,
    proposal: _Proposal,
    action: str,
    invoices: list[tuple],
    line_cents: int,
    actor: str,
    run_business: str | None,
) -> str | None:
    ((invoice_id, amount, _),) = invoices
    before = _allocated(conn, invoice_id)
    if action == "resolved" and line_cents > amount - before:
        raise ValueError(
            "the line is larger than what the invoice still owes; an overpayment cannot be posted"
        )
    conn.execute(ALLOCATE_SQL, [proposal.line_id, invoice_id, None, line_cents, actor])
    if amount - before - line_cents <= FEE_TOLERANCE_CENTS:
        conn.execute("UPDATE ledger.invoice SET status = 'paid' WHERE id = %s", [invoice_id])
    # A part payment leaves the invoice open, and the match is still learned.
    return _remember(conn, proposal, action, [invoice_id], actor, run_business)


def _memory_refusal(proposal: _Proposal, run_business: str | None) -> str | None:
    """Why this decision teaches no memory, "" when memory is off, None when it may teach.

    NOTE: a proposal whose run has no runstate.run row (the memory experiment and direct
    queue calls in tests) has no loaded business to compare with, so it is trusted as today.
    The upgrade path is to store the loaded business in a code-controlled table at db.reset
    and compare with that.
    """
    if proposal.business is None or proposal.policy != "review":
        return ""
    if run_business is not None and run_business != proposal.business:
        return "refused: the proposal memory business differs from its run"
    return None


def _memory_payee(conn: psycopg.Connection, line_id: str) -> str | None:
    """The payee as memory stores it, or None when its raw, normalized or cut text holds
    personal data."""
    row = conn.execute("SELECT payee FROM ledger.bank_line WHERE id = %s", [line_id]).fetchone()
    raw = row[0]
    descriptor = payee_descriptor(raw)
    # Dots or slashes in a phone number can defeat the patterns on the raw text, and the cut
    # to 20 characters can drop the digits that match once they are normalized, so the full
    # normalized text, before the cut, is checked as well.
    normalized = normalize_name(raw)
    if redact(raw) != raw or redact(normalized) != normalized or redact(descriptor) != descriptor:
        return None
    return descriptor


def _learned(inserted: bool, approvals: int) -> str:
    return "learned" if inserted or approvals == 1 else "strengthened"


def _remember(
    conn: psycopg.Connection,
    proposal: _Proposal,
    action: str,
    invoice_ids: list[str],
    actor: str,
    run_business: str | None,
) -> str | None:
    """Teach reviewer memory the payer agreement of a posted match, or say why not.

    Called only from a posting helper, inside the reviewer transaction, after the posting.
    The payee is read from ledger.bank_line and the contact from ledger.invoice, so no model
    text, no rationale, no memo and no reference can enter memory. Only a proposal queued
    with memory on and decided by a reviewer (policy review) writes anything.
    """
    refusal = _memory_refusal(proposal, run_business)
    if refusal is not None:
        return refusal or None
    contact = _single_contact(conn, invoice_ids)
    if contact is None:
        return None
    payee = _memory_payee(conn, proposal.line_id)
    if payee is None:
        return "refused: the payee matches a redaction pattern"
    # A row a reviewer revoked becomes active again only through a new reviewer decision,
    # and starts again at one approval.
    inserted, approvals = conn.execute(
        "INSERT INTO memory.payer AS m"
        " (business, scope, payee, contact_id, approvals, status, provenance)"
        f" VALUES (%s, %s, %s, %s, 1, 'active', jsonb_build_array({PROVENANCE_SQL}))"
        " ON CONFLICT (business, scope, payee, contact_id) DO UPDATE SET"
        " approvals = CASE WHEN m.status = 'active' THEN m.approvals + 1 ELSE 1 END,"
        " status = 'active', provenance = m.provenance || EXCLUDED.provenance"
        " RETURNING (xmax = 0) AS inserted, approvals",
        [
            proposal.business,
            proposal.scope,
            payee,
            contact,
            proposal.run_id,
            proposal.line_id,
            proposal.id,
            actor,
            proposal.policy,
            action,
        ],
    ).fetchone()
    return _learned(inserted, approvals)
