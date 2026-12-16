"""The agent's four tools, bound to one bank line.

No tool writes to the ledger. Every sum, difference and tolerance is computed here, so the
model only chooses. A proposal may cite only invoices that search_candidates returned in
the same conversation, and it is verified before it can reach the review queue.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import psycopg

from recon import memory as memory_store
from recon.db import as_role
from recon.score import Decision
from recon.synth import (
    APPROXIMATE_PAYER_THRESHOLD,
    FEE_TOLERANCE_CENTS,
    PAYER_THRESHOLD,
    BankLine,
)

SEARCH_LIMIT = 25
MAX_COMBINATION_IDS = 25  # C(25, 3) = 2300 sums: bounded, and cheap
MAX_INVOICES_PER_MATCH = 3
COMBO_GUARD = (
    "guard: open invoices of a plausible payer sum to this payment; call find_combinations"
    " before escalating, or call escalate again to confirm"
)
CANDIDATE_GUARD = (
    "guard: an unambiguous open exact or fee_window candidate exists for this payer;"
    " propose_match if appropriate, or call escalate again to confirm"
)


@dataclass(frozen=True)
class Row:
    """An open invoice as the search returns it.

    payee_similarity compares the invoice's payer with the bank line's own payee, never with
    text the model supplied, so the model cannot steer the payer check.
    """

    invoice: str
    contact_id: str
    payee: str
    amount_cents: int
    issued: date
    payee_similarity: float
    known: int | None = None


Search = Callable[[BankLine, str, str], list[Row]]


def _string(description: str) -> dict:
    return {"type": "string", "description": description}


def _ids(description: str) -> dict:
    return {"type": "array", "items": {"type": "string"}, "description": description}


def _tool(name: str, description: str, properties: dict[str, dict]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS = [
    _tool(
        "search_candidates",
        "Find open invoices for this bank line: same amount, a matching invoice number, or a"
        " payer whose name is similar. Each result says how its amount relates to the line.",
        {
            "payee": _string("Payer name to look for, as you read it on the line."),
            "invoice_number": _string("An invoice number seen on the line, or an empty string."),
        },
    ),
    _tool(
        "find_combinations",
        "Find sets of 2 or 3 invoices of one payer that add up exactly to the line amount.",
        {"invoice_ids": _ids("Invoices returned by search_candidates, at most 25.")},
    ),
    _tool(
        "propose_match",
        "Propose matching the line to 1 to 3 invoices of one payer. Code checks the amounts;"
        " a human or the approval policy decides whether it is posted.",
        {
            "invoice_ids": _ids("Invoices returned by search_candidates."),
            "rationale": _string("One or two sentences for the reviewer. No personal data."),
        },
    ),
    _tool(
        "escalate",
        "Send the line to a human when no match is clearly supported.",
        {"reason": _string("Why, in one sentence. No personal data.")},
    ),
]


def dollars(cents: int, sign: bool = False) -> str:
    text = f"{abs(cents) / 100:,.2f}"
    if sign and cents > 0:
        return "+" + text
    return ("-" if cents < 0 else "") + text


def relation(invoice_cents: int, line_cents: int) -> str:
    difference = invoice_cents - line_cents
    if difference == 0:
        return "exact"
    if 0 < difference <= FEE_TOLERANCE_CENTS:
        return "fee_window"
    return "larger" if difference > 0 else "smaller"


def digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def names(line: BankLine, invoice_id: str) -> bool:
    """True if the reference or memo contains the invoice number as a whole token."""
    pattern = rf"(?<![A-Za-z0-9]){re.escape(invoice_id)}(?![A-Za-z0-9])"
    return re.search(pattern, f"{line.reference} {line.memo}", re.IGNORECASE) is not None


class Toolbox:
    def __init__(self, line: BankLine, search: Search, payer_check: bool = True) -> None:
        self.line = line
        self.payer_check = payer_check
        self._search = search
        self.seen: dict[str, Row] = {}

    def call(self, name: str, arguments: str) -> tuple[dict, Decision | None]:
        handlers = {
            "search_candidates": self.search_candidates,
            "find_combinations": self.find_combinations,
            "propose_match": self.propose_match,
            "escalate": self.escalate,
        }
        if name not in handlers:
            return {"error": f"unknown tool {name!r}"}, None
        try:
            args = json.loads(arguments)
            return handlers[name](**args)
        except (json.JSONDecodeError, TypeError, RecursionError) as exc:
            return {"error": f"bad arguments for {name}: {exc}"}, None
        except psycopg.DataError as exc:
            return {"error": f"the database rejected that input: {type(exc).__name__}"}, None

    def search_candidates(self, payee: str, invoice_number: str) -> tuple[dict, None]:
        rows = self._search(self.line, payee, invoice_number)
        self.seen.update({r.invoice: r for r in rows})
        candidates = []
        for r in rows:
            candidate = {
                "invoice": r.invoice,
                "payee": r.payee,
                "amount": dollars(r.amount_cents),
                "issued": r.issued.isoformat(),
                "difference": dollars(r.amount_cents - self.line.amount_cents, sign=True),
                "relation": relation(r.amount_cents, self.line.amount_cents),
                "payee_similarity": round(r.payee_similarity, 2),
            }
            if r.known is not None:
                candidate["known_payer"] = True
            candidates.append(candidate)
        return {"line_amount": dollars(self.line.amount_cents), "candidates": candidates}, None

    def _unseen(self, ids: list[str]) -> dict | None:
        unknown = [i for i in ids if i not in self.seen]
        if unknown:
            return {"error": f"{unknown} were not returned by search_candidates for this line"}
        return None

    def find_combinations(self, invoice_ids: list[str]) -> tuple[dict, None]:
        ids = list(dict.fromkeys(invoice_ids))
        if len(ids) > MAX_COMBINATION_IDS:
            return {"error": f"pass at most {MAX_COMBINATION_IDS} invoices"}, None
        if error := self._unseen(ids):
            return error, None
        rows = [self.seen[i] for i in ids]
        combos = [
            [r.invoice for r in combo]
            for size in (2, 3)
            for combo in itertools.combinations(rows, size)
            if len({r.contact_id for r in combo}) == 1
            and sum(r.amount_cents for r in combo) == self.line.amount_cents
        ]
        return {"exact_combinations": combos[:10]}, None

    def _competing_exact_candidates(self, excluded_contact_id: str) -> list[Row]:
        # NOTE: relies on SEARCH_LIMIT = 25 bringing all plausible open exact-amount rows into
        # self.seen (verified max 3 exact-amount invoices per line in A, B and C); an external
        # ledger with >24 open exact-amount invoices on one amount needs an uncapped SQL check.
        return [
            other
            for other in self.seen.values()
            if other.contact_id != excluded_contact_id
            and other.amount_cents == self.line.amount_cents
            and other.payee_similarity >= PAYER_THRESHOLD
        ]

    def _has_competing_fee_payer(self, excluded_contact_id: str) -> bool:
        return any(
            other.contact_id != excluded_contact_id
            and 0 < other.amount_cents - self.line.amount_cents <= FEE_TOLERANCE_CENTS
            and other.payee_similarity >= APPROXIMATE_PAYER_THRESHOLD
            for other in self.seen.values()
        )

    def _name_vouches(self, rows: list[Row]) -> bool:
        if not self.payer_check:
            return True
        if not any(self.line.reference == r.invoice for r in rows):
            return False
        cid = rows[0].contact_id
        return not self._competing_exact_candidates(cid) and not self._has_competing_fee_payer(cid)

    def _competing_candidate_problem(self, rows: list[Row]) -> str | None:
        if not self.payer_check or rows[0].known is not None:
            return None
        competitors = self._competing_exact_candidates(rows[0].contact_id)
        if not competitors:
            return None
        if sum(r.amount_cents for r in rows) == self.line.amount_cents:
            if any(c.payee_similarity > rows[0].payee_similarity + 1e-6 for c in competitors):
                return (
                    "another open invoice for the exact amount matches the bank payee more closely"
                )
            return None
        return "another open invoice matches the exact amount for a plausible payer"

    def _shape_problem(self, ids: list[str]) -> str | None:
        if not ids:
            return "name at least one invoice"
        if len(set(ids)) != len(ids):
            return "an invoice is named twice"
        if len(ids) > MAX_INVOICES_PER_MATCH:
            return f"a payment can settle at most {MAX_INVOICES_PER_MATCH} invoices"
        if error := self._unseen(ids):
            return error["error"]
        return None

    def verify(self, ids: list[str]) -> str | None:
        """Why the books would not support this match, or None if they would."""
        if problem := self._shape_problem(ids):
            return problem
        rows = [self.seen[i] for i in ids]
        if len({r.contact_id for r in rows}) > 1:
            return "all invoices in one match must belong to the same payer"
        vouched = self._name_vouches(rows) or rows[0].known is not None
        if not vouched and rows[0].payee_similarity < PAYER_THRESHOLD:
            return "the invoice belongs to a different payer than the one on the bank line"
        if problem := self._amount_problem(rows, vouched):
            return problem
        return self._competing_candidate_problem(rows)

    def _amount_problem(self, rows: list[Row], vouched: bool) -> str | None:
        line = self.line.amount_cents
        if line <= 0:
            return "money out cannot settle customer invoices"
        difference = sum(r.amount_cents for r in rows) - line
        if len(rows) > 1 and difference != 0:
            return f"several invoices must add up exactly; they differ by {dollars(difference)}"
        if difference < 0:
            return "the line is larger than the invoice; overpayments go to a human"
        return self._approximate_problem(rows, difference, vouched)

    def _approximate_problem(self, rows: list[Row], difference: int, vouched: bool) -> str | None:
        weak_name = rows[0].payee_similarity < APPROXIMATE_PAYER_THRESHOLD
        if difference > 0 and not vouched and weak_name:
            return "an amount that is not exact needs a payer whose name clearly matches the line"
        if difference > FEE_TOLERANCE_CENTS and not names(self.line, rows[0].invoice):
            return "a part payment needs remittance text naming the invoice"
        return None

    def memory_of(self, ids: list[str]) -> int | None:
        """The memory row a verified proposal relies on, or None if its name suffices."""
        if not ids or any(i not in self.seen for i in ids):
            return None
        rows = [self.seen[i] for i in ids]
        known = rows[0].known
        if known is None or self._name_vouches(rows):
            return None
        difference = sum(r.amount_cents for r in rows) - self.line.amount_cents
        threshold = PAYER_THRESHOLD if difference == 0 else APPROXIMATE_PAYER_THRESHOLD
        return known if rows[0].payee_similarity < threshold else None

    def _plausible(self, row: Row) -> bool:
        return (
            not self.payer_check or row.payee_similarity >= PAYER_THRESHOLD or row.known is not None
        )

    def _has_exact_sum(self, group: list[Row]) -> bool:
        pool = group[:MAX_COMBINATION_IDS]
        target = self.line.amount_cents
        return any(
            sum(r.amount_cents for r in combo) == target
            for size in (2, 3)
            for combo in itertools.combinations(pool, size)
        )

    def _missed_combination(self) -> str | None:
        target = self.line.amount_cents
        groups: dict[str, list[Row]] = {}
        for row in self.seen.values():
            if self._plausible(row) and row.amount_cents < target:
                groups.setdefault(row.contact_id, []).append(row)
        if any(len(g) >= 2 and self._has_exact_sum(g) for g in groups.values()):
            return COMBO_GUARD
        return None

    def _exact_qualifies(self, row: Row) -> bool:
        if row.amount_cents != self.line.amount_cents:
            return False
        if row.known is not None or row.payee_similarity >= APPROXIMATE_PAYER_THRESHOLD:
            return True
        return (
            self.line.reference == row.invoice
            and not self._competing_exact_candidates(row.contact_id)
            and not self._has_competing_fee_payer(row.contact_id)
        )

    def _fee_qualifies(self, row: Row) -> bool:
        difference = row.amount_cents - self.line.amount_cents
        if not 0 < difference <= FEE_TOLERANCE_CENTS:
            return False
        return row.known is not None or row.payee_similarity >= APPROXIMATE_PAYER_THRESHOLD

    def escalation_problem(self, *, combined: bool, proposed: bool) -> str | None:
        """A soft, one-shot guard nudge for a premature escalation, or None."""
        if self.line.amount_cents <= 0:
            return None
        if not combined and (problem := self._missed_combination()):
            return problem
        if not proposed:
            contacts = {
                row.contact_id
                for row in self.seen.values()
                if self._exact_qualifies(row) or self._fee_qualifies(row)
            }
            if len(contacts) == 1:
                return CANDIDATE_GUARD
        return None

    def propose_match(self, invoice_ids: list[str], rationale: str) -> tuple[dict, Decision | None]:
        if problem := self.verify(invoice_ids):
            return {"error": problem}, None
        decision = Decision(
            self.line.id,
            "match",
            tuple(invoice_ids),
            rationale=rationale,
            memory=self.memory_of(invoice_ids),
        )
        return {"status": "proposed"}, decision

    def escalate(self, reason: str) -> tuple[dict, Decision]:
        return {"status": "escalated"}, Decision(self.line.id, "escalate", rationale=reason)


SEARCH_SQL = r"""
SELECT i.id, i.contact_id, c.payee, i.amount_cents, i.issued,
       similarity(c.payee, %(line_payee)s) AS line_similarity,
       (%(digits)s <> '' AND regexp_replace(i.id, '\D', '', 'g') = %(digits)s) AS named,
       greatest(similarity(c.payee, %(payee)s), similarity(c.payee, %(line_payee)s)) AS score
FROM ledger.invoice i
JOIN ledger.contact c ON c.id = i.contact_id
WHERE i.status = 'open' AND i.issued <= %(posted)s
  AND (i.amount_cents = %(amount)s
       OR (%(digits)s <> '' AND regexp_replace(i.id, '\D', '', 'g') = %(digits)s)
       OR similarity(c.payee, %(payee)s) >= 0.3
       OR similarity(c.payee, %(line_payee)s) >= 0.3)
ORDER BY named DESC, (i.amount_cents = %(amount)s) DESC, score DESC, i.issued DESC, i.id
LIMIT %(limit)s
"""

# The same search, plus the active memory row that maps this line's payee to an invoice's
# contact. The remembered contact's open invoices are returned whatever their amount, and
# they sort before equally named and equally exact rows.
MEMORY_SEARCH_SQL = r"""
SELECT i.id, i.contact_id, c.payee, i.amount_cents, i.issued,
       similarity(c.payee, %(line_payee)s) AS line_similarity,
       m.id AS memory_row,
       (%(digits)s <> '' AND regexp_replace(i.id, '\D', '', 'g') = %(digits)s) AS named,
       greatest(similarity(c.payee, %(payee)s), similarity(c.payee, %(line_payee)s)) AS score
FROM ledger.invoice i
JOIN ledger.contact c ON c.id = i.contact_id
LEFT JOIN memory.payer m ON m.business = %(business)s AND m.scope = %(scope)s
  AND m.payee = %(memory_payee)s AND m.contact_id = c.id AND m.status = 'active'
WHERE i.status = 'open' AND i.issued <= %(posted)s
  AND (i.amount_cents = %(amount)s
       OR (%(digits)s <> '' AND regexp_replace(i.id, '\D', '', 'g') = %(digits)s)
       OR similarity(c.payee, %(payee)s) >= 0.3
       OR similarity(c.payee, %(line_payee)s) >= 0.3
       OR m.id IS NOT NULL)
ORDER BY named DESC, (i.amount_cents = %(amount)s) DESC, (m.id IS NOT NULL) DESC,
         score DESC, i.issued DESC, i.id
LIMIT %(limit)s
"""


def db_search(conn: psycopg.Connection, memory: memory_store.Scope | None = None) -> Search:
    """search_candidates backed by Postgres, reading as the agent role."""

    def search(line: BankLine, payee: str, invoice_number: str) -> list[Row]:
        params: dict[str, Any] = {
            "payee": payee,
            "line_payee": line.payee,
            "digits": digits(invoice_number),
            "amount": line.amount_cents,
            "posted": line.posted,
            "limit": SEARCH_LIMIT,
        }
        sql = SEARCH_SQL
        width = 6
        if memory is not None:
            sql = MEMORY_SEARCH_SQL
            width = 7
            params.update(
                business=memory.business,
                scope=memory.scope,
                memory_payee=memory_store.normalize(line.payee),
            )
        with as_role(conn, "recon_agent"):
            return [Row(*r[:width]) for r in conn.execute(sql, params)]

    return search
