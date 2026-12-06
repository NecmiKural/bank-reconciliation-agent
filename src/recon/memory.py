"""Reviewer memory: the payer agreements a reviewer has already confirmed.

One row per business, scope, normalized bank payee and contact, with an approval count, an
active or revoked status and one provenance entry per decision. Only `db.review` and
`db.resolve` write it, as the reviewer role, in the transaction that writes the audit row,
and only from columns code already verified: `ledger.bank_line.payee` and the contact of the
matched invoices. The agent role reads it through `known`. Clearing is an explicit command,
with one exception: the memory experiment deletes each repeat's own scope when the repeat ends.

The design and the experiment it serves are in docs/memory-experiment.md, section "Memory".
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

from recon import db, synth

ENTRY_SQL = (
    "jsonb_build_object('actor', %s::text, 'role', current_user, 'action', 'revoked',"
    " 'note', %s::text, 'at', now())"
)


@dataclass(frozen=True)
class Scope:
    """The memory one run may read and teach: a business and an experiment scope."""

    business: str
    scope: str


def normalize(payee: str) -> str:
    """The stored form of a bank payee, computed in code from the line's own text."""
    return synth.payee_descriptor(payee)


@dataclass(frozen=True)
class Known:
    """What a decision path may use: contacts with an active row and each row's approvals."""

    seen: frozenset[str]
    approvals: dict[int, int]


def known(conn: psycopg.Connection, scope: Scope) -> Known:
    """The active rows of one scope, read with the agent's privileges only."""
    with db.as_role(conn, "recon_agent"):
        found = conn.execute(
            "SELECT id, contact_id, approvals FROM memory.payer"
            " WHERE business = %s AND scope = %s AND status = 'active'",
            [scope.business, scope.scope],
        ).fetchall()
    return Known(frozenset(contact for _, contact, _ in found), {row: n for row, _, n in found})


@dataclass(frozen=True)
class Row:
    """One memory row as an operator sees it."""

    id: int
    business: str
    scope: str
    payee: str
    contact_id: str
    approvals: int
    status: str
    provenance: list[dict]


def rows(
    conn: psycopg.Connection, business: str | None = None, scope: str | None = None
) -> list[Row]:
    """Every memory row, optionally of one business and scope, ordered by id."""
    where, params = [], []
    if business is not None:
        where.append("business = %s")
        params.append(business)
    if scope is not None:
        where.append("scope = %s")
        params.append(scope)
    clause = f" WHERE {' AND '.join(where)}" if where else ""
    with db.as_role(conn, "recon_reviewer"):
        found = conn.execute(
            "SELECT id, business, scope, payee, contact_id, approvals, status, provenance"
            f" FROM memory.payer{clause} ORDER BY id",
            params,
        ).fetchall()
    return [Row(*row) for row in found]


def revoke(conn: psycopg.Connection, row_id: int, actor: str, note: str = "") -> None:
    """Revoke one row by hand, with a provenance entry, as the reviewer."""
    with db.as_role(conn, "recon_reviewer"):
        row = conn.execute("SELECT status FROM memory.payer WHERE id = %s", [row_id]).fetchone()
        if row is None:
            raise LookupError(f"no memory row {row_id}")
        if row[0] == "revoked":
            raise ValueError(f"memory row {row_id} is already revoked")
        conn.execute(
            "UPDATE memory.payer SET status = 'revoked', provenance = provenance ||"
            f" jsonb_build_array({ENTRY_SQL}) WHERE id = %s",
            [actor, note, row_id],
        )


def clear(conn: psycopg.Connection, business: str, scope: str | None = None) -> int:
    """Delete the rows of a business, or of one scope of it, and return the count.

    Callers: `recon memory clear`, and the memory experiment for a repeat's own scope when the
    repeat ends; nothing else deletes memory.
    """
    if scope is None:
        result = conn.execute("DELETE FROM memory.payer WHERE business = %s", [business])
    else:
        result = conn.execute(
            "DELETE FROM memory.payer WHERE business = %s AND scope = %s", [business, scope]
        )
    return result.rowcount
