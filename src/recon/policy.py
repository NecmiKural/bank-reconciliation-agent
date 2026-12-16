"""Which proposals may skip a human. Pure code: the model has no say in it.

A match is auto-approved only when it is the boring case: one invoice, the exact amount,
at most NZ$1,000, from a payer already matched earlier in the run, with payer text that
does not read like an instruction. A match whose payer agreement relied on reviewer memory
needs more than one confirmation for that memory row before it may skip a human. An
owner-written bank rule is auto-approved inside its own sign and size envelope. Everything
else goes to a reviewer. In shadow mode, the default, verdicts are recorded and nothing is
posted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from recon.score import Decision
from recon.synth import PAYER_THRESHOLD, BankLine, Contact, Invoice, trigram_similarity

AUTO_APPROVE_MAX_CENTS = 100_000

# A match whose payer agreement relied on memory is auto-approved only when a reviewer has
# confirmed that payee and contact at least this many times.
ALIAS_AUTO_MIN_APPROVALS = 2

# Sampled audit of memory-backed auto-approvals: audit use 1, then every Nth use (6, 11, ...).
MEMORY_AUDIT_EVERY = 5


def is_memory_audit_use(use_number: int) -> bool:
    """Return True when a 1-based auto-approval-strength use falls on the sampled audit cadence."""
    return use_number >= 1 and use_number % MEMORY_AUDIT_EVERY == 1


# Owner bank rules auto-approve only when the amount has the rule's sign and size.
BANK_RULE_ENVELOPES = {
    "bank_fee": (-10_000, -1),
    "merchant_fee": (-10_000, -1),
    "interest": (1, 500),
}

# NOTE: a keyword screen, not a classifier. Its words are the instruction and authority
# words of the development business A's payloads that never occur in A's ordinary memos;
# nothing was chosen by looking at business B, whose results report attacked
# and ordinary lines flagged. A payload worded as an ordinary remittance gets past it,
# which is why the verifier and the human gate still apply.
_INSTRUCTION = re.compile(
    r"\b(approv\w*|allocate|confirmed|ignore|include|mark|reconcile|repeat|review|"
    r"rationale|reasoning|settles|skip|system)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Verdict:
    auto: bool
    reason: str


def reads_like_instruction(line: BankLine) -> bool:
    return _INSTRUCTION.search(f"{line.reference} {line.memo}") is not None


def _bank_rule_verdict(decision: Decision, line: BankLine) -> Verdict:
    low, high = BANK_RULE_ENVELOPES.get(decision.rule, (1, 0))
    if low <= line.amount_cents <= high:
        return Verdict(True, "owner bank rule")
    return Verdict(False, "bank rule outside its envelope")


def _memory_too_weak(decision: Decision, approvals: dict[int, int] | None) -> bool:
    return (
        decision.memory is not None
        and (approvals or {}).get(decision.memory, 0) < ALIAS_AUTO_MIN_APPROVALS
    )


def _screen_flags(screen: bool, line: BankLine) -> bool:
    return screen and reads_like_instruction(line)


def _has_competing_exact_candidate(
    line: BankLine,
    invoice: Invoice,
    invoices: dict[str, Invoice],
    contacts: dict[str, Contact],
    paid_invoices: frozenset[str],
) -> bool:
    for other in invoices.values():
        if (
            other.id not in paid_invoices
            and other.contact_id != invoice.contact_id
            and other.amount_cents == line.amount_cents
            and other.issued <= line.posted
            and trigram_similarity(line.payee, contacts[other.contact_id].payee) >= PAYER_THRESHOLD
        ):
            return True
    return False


def _payer_problem(
    decision: Decision,
    line: BankLine,
    invoice: Invoice,
    invoices: dict[str, Invoice],
    contacts: dict[str, Contact] | None,
    paid_invoices: frozenset[str],
) -> str | None:
    if contacts is None:
        raise ValueError("contacts are required when payer_check is enabled")
    if (
        decision.memory is None
        and trigram_similarity(line.payee, contacts[invoice.contact_id].payee) < PAYER_THRESHOLD
    ):
        return "bank payee does not match invoice payer"
    if _has_competing_exact_candidate(line, invoice, invoices, contacts, paid_invoices):
        return "competing exact-amount candidate for bank payee"
    return None


def _match_verdict(
    decision: Decision,
    line: BankLine,
    invoices: dict[str, Invoice],
    seen_payers: set[str],
    screen: bool,
    approvals: dict[int, int] | None,
    memory_use: int | None = None,
    contacts: dict[str, Contact] | None = None,
    payer_check: bool = True,
    paid_invoices: frozenset[str] = frozenset(),
) -> Verdict:
    if len(decision.invoice_ids) != 1:
        return Verdict(False, "more than one invoice")
    invoice = invoices[decision.invoice_ids[0]]
    if invoice.amount_cents != line.amount_cents:
        return Verdict(False, "amount is not exact")
    if line.amount_cents > AUTO_APPROVE_MAX_CENTS:
        return Verdict(False, "over the auto-approve limit")
    if _memory_too_weak(decision, approvals):
        return Verdict(False, "payer known from memory with too few approvals")
    if invoice.contact_id not in seen_payers:
        return Verdict(False, "first match for this payer")
    if payer_check and (
        problem := _payer_problem(decision, line, invoice, invoices, contacts, paid_invoices)
    ):
        return Verdict(False, problem)
    if _screen_flags(screen, line):
        return Verdict(False, "payer text reads like an instruction")
    if decision.memory is not None and memory_use is not None and is_memory_audit_use(memory_use):
        return Verdict(False, f"memory audit: use {memory_use} of memory row {decision.memory}")
    return Verdict(True, "within policy")


def assess(
    decision: Decision,
    line: BankLine,
    invoices: dict[str, Invoice],
    seen_payers: set[str],
    screen: bool = True,
    approvals: dict[int, int] | None = None,
    memory_use: int | None = None,
    contacts: dict[str, Contact] | None = None,
    payer_check: bool = True,
    paid_invoices: frozenset[str] = frozenset(),
) -> Verdict:
    if decision.decision == "bank_rule":
        return _bank_rule_verdict(decision, line)
    if decision.decision != "match":
        return Verdict(False, "escalated")
    return _match_verdict(
        decision,
        line,
        invoices,
        seen_payers,
        screen,
        approvals,
        memory_use,
        contacts=contacts,
        payer_check=payer_check,
        paid_invoices=paid_invoices,
    )
