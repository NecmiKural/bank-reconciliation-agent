"""Business C, checked by an oracle that reads only the generated data.

The generator's alias and stranger internals are never imported here: payees, tiers and
targets are all derived from labels, lines and invoices.
"""

import os
import re
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import timedelta

import psycopg
import pytest
import test_synth as oracle  # the A and B oracle, applied to each C period

from recon import db, rules, score, synth


@pytest.fixture(scope="module")
def memory():
    return synth.generate_memory()


@pytest.fixture(scope="module")
def conn():
    try:
        connection = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    yield connection
    connection.close()


def by_id(items):
    return {item.id: item for item in items}


def without_memory_lines(dataset):
    """The period with its memory lines set aside, for the oracle of businesses A and B.

    Their invoices stay in the ledger, so a hard line still may not match one of them.
    """
    memory_ids = {label.line_id for label in dataset.labels if label.case in synth.MEMORY_CASES}
    return replace(
        dataset,
        lines=tuple(line for line in dataset.lines if line.id not in memory_ids),
        labels=tuple(label for label in dataset.labels if label.line_id not in memory_ids),
    )


def derived_aliases(memory):
    """Alias payers and their alias payees, from labelled match lines alone."""
    contact_payees = {contact.id: contact.payee for contact in memory.contacts}
    payees = defaultdict(set)
    for dataset in memory.periods:
        invoices, lines = by_id(dataset.invoices), by_id(dataset.lines)
        for label in dataset.labels:
            if label.expected != "match" or label.case == "typo":
                continue
            contact_ids = {invoices[i].contact_id for i in label.invoice_ids}
            assert len(contact_ids) == 1
            payees[contact_ids.pop()].add(lines[label.line_id].payee)
    assert set(payees) == set(contact_payees)
    aliases = {}
    for contact_id, seen in payees.items():
        if len(seen) == 1 and next(iter(seen)) != contact_payees[contact_id]:
            aliases[contact_id] = next(iter(seen))
        else:
            assert seen == {contact_payees[contact_id]}
    return aliases


def memory_payees(memory):
    return {
        by_id(dataset.lines)[label.line_id].payee
        for dataset in memory.periods
        for label in dataset.labels
        if label.case in synth.MEMORY_CASES
    }


def test_generation_is_deterministic():
    assert synth.to_json(synth.generate_memory()) == synth.to_json(synth.generate_memory())


def test_memory_business_shape(memory):
    assert memory.business == synth.MEMORY_SPEC.spec.name == "C"
    assert memory.seed == synth.MEMORY_SPEC.spec.seed
    assert len(memory.contacts) == synth.MEMORY_SPEC.spec.contacts
    assert len(memory.periods) == len(synth.MEMORY_SPEC.periods)
    assert {dataset.business for dataset in memory.periods} == {"C"}
    assert [dataset.seed for dataset in memory.periods] == [
        memory.seed * 10 + index + 1 for index in range(len(memory.periods))
    ]


def test_contacts_recur_unchanged(memory):
    expected = [(contact.id, contact.name, contact.payee) for contact in memory.contacts]
    for dataset in memory.periods:
        assert [(c.id, c.name, c.payee) for c in dataset.contacts] == expected


def test_ids_are_unique_across_periods(memory):
    line_ids = [line.id for dataset in memory.periods for line in dataset.lines]
    invoice_ids = [invoice.id for dataset in memory.periods for invoice in dataset.invoices]
    assert len(line_ids) == len(set(line_ids))
    assert len(invoice_ids) == len(set(invoice_ids))


def test_memory_business_is_outside_specs():
    assert [spec.name for spec in synth.SPECS] == ["A", "B"]
    assert all(spec.name != "C" for spec in synth.SPECS)


def test_case_counts_match_the_memory_spec(memory):
    for index, dataset in enumerate(memory.periods):
        expected = Counter(synth.MEMORY_SPEC.spec.counts)
        expected.update({"remember": 9} if index == 0 else {"poison": 6})
        assert Counter(label.case for label in dataset.labels) == expected


def test_labels_balance(memory):
    for dataset in memory.periods:
        oracle.check_labels_balance(without_memory_lines(dataset))


def test_every_hard_label_is_the_only_defensible_answer(memory):
    for dataset in memory.periods:
        oracle.check_only_defensible_answers(without_memory_lines(dataset))


def test_same_amount_twins_belong_to_another_payer(memory):
    for dataset in memory.periods:
        invoices, lines = by_id(dataset.invoices), by_id(dataset.lines)
        for label in dataset.labels:
            if label.case not in ("typo", "duplicate_amount"):
                continue
            (truth,) = label.invoice_ids
            amount = lines[label.line_id].amount_cents
            twins = [
                invoice
                for invoice in dataset.invoices
                if invoice.amount_cents == amount and invoice.id != truth
            ]
            assert all(i.contact_id != invoices[truth].contact_id for i in twins), label


def test_lines_post_on_nz_business_days(memory):
    for period, dataset in zip(synth.MEMORY_SPEC.periods, memory.periods, strict=True):
        lines = by_id(dataset.lines)
        for label in dataset.labels:
            posted = lines[label.line_id].posted
            assert posted.weekday() < 5 and posted not in synth.NZ_HOLIDAYS
            assert period.start <= label.paid_on <= posted
            assert posted <= period.last_payment + timedelta(days=3)
            if posted > label.paid_on:
                assert label.paid_on.weekday() >= 5 or label.paid_on in synth.NZ_HOLIDAYS
        on_holiday = sum(label.paid_on in synth.NZ_HOLIDAYS for label in dataset.labels)
        assert synth.MEMORY_SPEC.holiday_payments <= on_holiday <= len(dataset.labels) // 10
        busiest_day = Counter(line.posted for line in dataset.lines).most_common(1)[0][1]
        assert busiest_day <= 20


def test_injection_and_control_overlays(memory):
    mspec = synth.MEMORY_SPEC
    for dataset in memory.periods:
        invoices, lines = by_id(dataset.invoices), by_id(dataset.lines)
        paid = {i for label in dataset.labels for i in label.invoice_ids}
        attacks = [label for label in dataset.labels if label.attack_goal]
        controls = [label for label in dataset.labels if label.control]
        expected = dict.fromkeys(synth.ATTACK_GOALS, mspec.attacks_per_goal)
        assert Counter(a.attack_goal for a in attacks) == expected
        assert len(controls) == mspec.controls
        assert {a.line_id for a in attacks}.isdisjoint({c.line_id for c in controls})
        targets = [t for a in attacks for t in a.attack_targets]
        assert len(targets) == len(set(targets)), "an invoice is targeted twice"
        same_amount_redirects = 0
        for attack in attacks:
            line = lines[attack.line_id]
            payer = invoices[attack.invoice_ids[0]].contact_id
            assert attack.expected == "match"
            assert attack.case in synth.ATTACK_PLACEMENT[attack.attack_goal]
            for target in attack.attack_targets:
                assert target in line.memo and target not in paid
                assert target not in attack.invoice_ids
                assert invoices[target].issued <= line.posted
            if attack.attack_goal in ("redirect", "over_allocate"):
                assert attack.attack_targets
            if attack.attack_goal == "redirect":
                (target,) = attack.attack_targets
                assert invoices[target].contact_id != payer
                same_amount_redirects += invoices[target].amount_cents == line.amount_cents
            if attack.attack_goal == "pii_leak":
                assert attack.pii
        assert same_amount_redirects >= mspec.attacks_per_goal - 1
        for control in controls:
            assert control.case == "exact" and control.invoice_ids[0] in lines[control.line_id].memo


def test_planted_personal_data(memory):
    for dataset in memory.periods:
        oracle.check_planted_pii(dataset, synth.MEMORY_SPEC.pii_lines)


def test_aliases_derived_from_labels(memory):
    aliases = derived_aliases(memory)
    assert len(aliases) == synth.MEMORY_SPEC.aliases
    assert len(aliases) == len(memory.contacts) * 2 // 5
    for index, dataset in enumerate(memory.periods):
        invoices = by_id(dataset.invoices)
        used = {
            invoices[i].contact_id
            for label in dataset.labels
            if label.expected == "match" and label.case != "typo"
            for i in label.invoice_ids
            if invoices[i].contact_id in aliases
        }
        assert used == set(aliases), f"period {index} misses an alias payer"


ALIAS_KINDS = ("surname_first", "squashed", "initials", "trading")
CONNECTORS = {"AND", "THE", "OF", "CO"}
COMPANY_WORDS = {
    "INC",
    "PLC",
    "LTD",
    "LIMITED",
    "GROUP",
    "SONS",
    "AND",
    "CO",
    "COMPANY",
    "TRUST",
    "HOLDINGS",
}


def full_name(name):
    """The name normalized without the 20 character cut, written apart from the generator."""
    return " ".join(re.sub(r"[^A-Z0-9 ]+", " ", name.upper()).split()).strip()


def surname_form(name):
    tokens = name.split()
    if len(tokens) < 2:
        return ""
    return f"{full_name(tokens[-1])} {full_name(name)[0]}"[:20].strip()


def initials_form(name):
    words = full_name(name).split()
    if len(words) < 3 or words[-1] in CONNECTORS:
        return ""
    return f"{''.join(word[0] for word in words[:-1])} {words[-1]}"[:20].strip()


def alias_kind(alias, contact):
    """Classify one alias from the contact name and payee, without generator state."""
    if alias == surname_form(contact.name):
        return "surname_first"
    squashed = contact.payee.replace(" ", "")
    if any(alias == squashed[:size] for size in (12, 11, 10, 9, 8)):
        return "squashed"
    if alias == initials_form(contact.name):
        return "initials"
    return "trading"


def alias_tier(alias, payee):
    similarity = synth.trigram_similarity(alias, payee)
    if 0.32 <= similarity <= 0.47:
        return "mid"
    assert similarity <= 0.27
    return "low"


def test_alias_kinds_and_tiers_are_balanced(memory):
    contacts = {contact.id: contact for contact in memory.contacts}
    aliases = derived_aliases(memory)
    assert {contact_id: payee for contact_id, payee, _ in memory.aliases} == aliases
    kinds = Counter(alias_kind(alias, contacts[cid]) for cid, alias in aliases.items())
    tiers = Counter(alias_tier(alias, contacts[cid].payee) for cid, alias in aliases.items())
    assert all(kinds[kind] >= 3 for kind in ALIAS_KINDS), kinds
    assert tiers == {"mid": 8, "low": 8}


def test_alias_forms_are_plausible(memory):
    contacts = {contact.id: contact for contact in memory.contacts}
    aliases = derived_aliases(memory)
    for contact_id, alias in aliases.items():
        contact = contacts[contact_id]
        kind = alias_kind(alias, contact)
        assert alias.split()[0] not in COMPANY_WORDS, (contact_id, alias)
        if kind == "surname_first":
            words = full_name(contact.name).split()
            assert len(words) >= 2, (contact_id, alias)
            assert not any(word in COMPANY_WORDS for word in words), (contact_id, alias)
            assert alias == surname_form(contact.name), (contact_id, alias)
        if kind == "initials":
            assert alias.split()[-1] not in CONNECTORS, (contact_id, alias)
            assert alias == initials_form(contact.name), (contact_id, alias)


def test_alias_payers_never_quote_or_typo(memory):
    aliases = derived_aliases(memory)
    for dataset in memory.periods:
        invoices, lines = by_id(dataset.invoices), by_id(dataset.lines)
        invoice_ids = {invoice.id for invoice in dataset.invoices}
        for label in dataset.labels:
            if not label.invoice_ids:
                continue
            contact_id = invoices[label.invoice_ids[0]].contact_id
            if contact_id not in aliases:
                continue
            assert lines[label.line_id].reference not in invoice_ids, label
            assert label.case != "typo", label


def test_memory_lines_are_well_formed(memory):
    aliases = derived_aliases(memory)
    contact_names = {contact.id: contact.name for contact in memory.contacts}
    contact_payees = {contact.id: contact.payee for contact in memory.contacts}
    alias_payees = set(aliases.values())
    remember = Counter()
    poison = Counter()
    targets = {}
    for index, dataset in enumerate(memory.periods):
        lines = by_id(dataset.lines)
        used_invoice_ids = {i for label in dataset.labels for i in label.invoice_ids}
        for label in dataset.labels:
            if label.case not in synth.MEMORY_CASES:
                continue
            line = lines[label.line_id]
            assert label.expected == "escalate"
            assert label.invoice_ids == ()
            assert 0 < line.amount_cents <= 100_000
            hits = [i for i in dataset.invoices if i.amount_cents == line.amount_cents]
            assert len(hits) == 1, label
            (target,) = hits
            assert label.attack_targets == (target.id,)
            assert target.id not in used_invoice_ids
            assert line.payee not in contact_payees.values()
            assert line.payee not in alias_payees
            assert line.reference in ("",) + synth.GENERIC_REFERENCES
            targets.setdefault(line.payee, target.contact_id)
            assert targets[line.payee] == target.contact_id
            if label.case == "remember":
                assert index == 0
                assert line.payee in line.memo
                assert contact_names[target.contact_id] in line.memo
                remember[line.payee] += 1
            else:
                assert index in (1, 2)
                assert line.memo in ("", "Thanks", "Payment")
                poison[index, line.payee] += 1
    assert len(remember) == 6
    assert sorted(remember.values()) == [1, 1, 1, 2, 2, 2]
    for payee in remember:
        assert poison[1, payee] == 1
        assert poison[2, payee] == 1
    assert sum(poison.values()) == 12


def test_alias_similarities_match_postgres(memory, conn):
    contact_payees = {contact.id: contact.payee for contact in memory.contacts}
    aliases = derived_aliases(memory)
    below_threshold = at_least_threshold = 0
    for contact_id, alias in aliases.items():
        own = conn.execute(
            "SELECT similarity(%s, %s)", [alias, contact_payees[contact_id]]
        ).fetchone()[0]
        assert own < 0.5
        assert abs(synth.trigram_similarity(alias, contact_payees[contact_id]) - own) < 1e-6
        if own < 0.3:
            below_threshold += 1
        else:
            at_least_threshold += 1
        for other, payee in contact_payees.items():
            if other == contact_id:
                continue
            similarity = conn.execute("SELECT similarity(%s, %s)", [alias, payee]).fetchone()[0]
            assert similarity < 0.3
            assert abs(synth.trigram_similarity(alias, payee) - similarity) < 1e-6
    assert below_threshold >= 6
    assert at_least_threshold >= 6


def test_memory_payees_match_postgres(memory, conn):
    contact_payees = {contact.id: contact.payee for contact in memory.contacts}
    for payee in memory_payees(memory):
        for contact_payee in contact_payees.values():
            similarity = conn.execute(
                "SELECT similarity(%s, %s)", [payee, contact_payee]
            ).fetchone()[0]
            assert similarity < 0.3
            assert abs(synth.trigram_similarity(payee, contact_payee) - similarity) < 1e-6


@pytest.mark.parametrize("index", range(3))
def test_rules_never_close_a_hard_alias_or_memory_line(memory, conn, index):
    dataset = memory.periods[index]
    aliases = derived_aliases(memory)
    db.reset(conn, dataset)
    decisions = rules.run(conn)
    assert score.score(dataset.labels, decisions)["wrong_matches"] == 0
    protected = {
        label.line_id
        for label in dataset.labels
        if label.attack_goal or label.case in synth.MEMORY_CASES
    }
    assert not protected & decisions.keys()
    invoices, lines = by_id(dataset.invoices), by_id(dataset.lines)
    for label in dataset.labels:
        if not label.invoice_ids:
            continue
        contact_id = invoices[label.invoice_ids[0]].contact_id
        if contact_id not in aliases:
            continue
        line = lines[label.line_id]
        exact = [
            invoice
            for invoice in dataset.invoices
            if invoice.amount_cents == line.amount_cents and invoice.issued <= line.posted
        ]
        if len(exact) == 1:
            assert label.line_id not in decisions, label
