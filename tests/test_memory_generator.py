"""Unit tests for business C generator helpers, using crafted inputs."""

import json
import random
from collections import Counter
from dataclasses import replace

import pytest
from faker import Faker

from recon import synth


class _FixedCompany:
    def company(self):
        return "TRADING NAME"


class _OrderedCompany:
    def __init__(self, names):
        self._names = iter(names)

    def company(self):
        return next(self._names)


class _FixedRandom(random.Random):
    def __init__(self, value, seed):
        super().__init__(seed)
        self.value = value

    def random(self):
        return self.value


class _ContactFake:
    def name(self):
        return "PERSON NAME"

    def company(self):
        return "COMPANY NAME"


def test_trigram_similarity_values():
    assert synth.trigram_similarity("", "") == 0.0
    assert synth.trigram_similarity("", "WORD") == 0.0
    assert synth.trigram_similarity("SMITH", "SMITH") == 1.0
    # SMITH and SMYTH share 3 of 9 trigrams: "  s", " sm" and "th ".
    assert synth.trigram_similarity("SMITH", "SMYTH") == pytest.approx(1 / 3)


def test_alias_candidates_order_and_shape():
    person = synth.Contact("C-1", "Anna Marie Smith", "ANNA MARIE SMITH")
    assert list(synth._alias_candidates("surname", person, True, _FixedCompany())) == [
        "SMITH A",
        "SMITH A M",
        "SMITH ANNA",
        "SMITH AN",
    ]
    # SMITH is five letters, so there is no five-letter cut of the surname.
    # One given name has no separate initials form.
    two_words = synth.Contact("C-4", "Anna Smith", "ANNA SMITH")
    assert list(synth._alias_candidates("surname", two_words, True, _FixedCompany())) == [
        "SMITH A",
        "SMITH ANNA",
        "SMITH AN",
    ]

    company = synth.Contact("C-2", "Alpha Beta Limited", "ALPHA BETA LIMITED")
    assert list(synth._alias_candidates("surname", company, False, _FixedCompany())) == []
    assert list(synth._alias_candidates("initials", company, False, _FixedCompany())) == [
        "AB LIMITED"
    ]
    squashed = company.payee.replace(" ", "")
    assert list(synth._alias_candidates("truncated", company, False, _FixedCompany())) == [
        squashed[:size] for size in (12, 11, 10, 9, 8)
    ]

    assert list(synth._alias_candidates("initials", person, True, _FixedCompany())) == []
    short_company = synth.Contact("C-3", "Alpha Limited", "ALPHA LIMITED")
    assert list(synth._alias_candidates("initials", short_company, False, _FixedCompany())) == []

    names = ["ONE LTD", "TWO LTD", "THREE LTD", "FOUR LTD", "FIVE LTD"]
    assert list(synth._alias_candidates("trading", person, True, _OrderedCompany(names))) == [
        synth.payee_descriptor(name) for name in names
    ]


def test_surname_keeps_a_letter_of_the_first_name():
    contact = synth.Contact("C-1", "Anna Marie Smithson", "ANNA MARIE SMITHSON")
    candidates = list(synth._alias_candidates("surname", contact, True, _FixedCompany()))
    assert "SMITHSON A" in candidates
    assert "SMITHSON" not in candidates
    for candidate in candidates:
        assert candidate != contact.payee.split()[-1]


def test_alias_slots_rotate_kinds_and_tiers():
    slots = synth._alias_slots(16)
    assert Counter(kind for _, kind in slots) == Counter({kind: 4 for kind in synth.ALIAS_KINDS})
    assert [tier for tier, _ in slots] == [
        "mid" if position % 2 == 0 else "low" for position in range(16)
    ]
    assert {kind for tier, kind in slots if tier == "mid"} == {"surname", "truncated"}
    assert {kind for tier, kind in slots if tier == "low"} == {"trading", "initials"}


def test_choose_aliases_raises_when_a_slot_has_no_candidate():
    contacts = [
        synth.Contact(f"C-{index}", f"Alpha Beta {index}", f"ALPHA BETA {index}")
        for index in range(1, 5)
    ]
    people = {contact.id: False for contact in contacts}
    with pytest.raises(RuntimeError, match="change the seed"):
        synth._choose_aliases(
            synth.MEMORY_SPEC, contacts, people, random.Random(0), _FixedCompany()
        )


def test_alias_passes_thresholds(monkeypatch):
    contact = synth.Contact("C-1", "Own", "OWN")
    other = synth.Contact("C-2", "Other", "OTHER")
    chosen = ["CHOSEN"]
    table = {}

    def similarity(a, b):
        return table.get((a, b), 0.0)

    monkeypatch.setattr(synth, "trigram_similarity", similarity)

    def passes(own, tier="mid", other_score=0.0, chosen_score=0.0):
        table.clear()
        table["CAND", "OWN"] = own
        table["CAND", "OTHER"] = other_score
        table["CAND", "CHOSEN"] = chosen_score
        return synth._alias_passes("CAND", contact, tier, [contact, other], chosen)

    assert not synth._alias_passes("", contact, "low", [contact, other], chosen)
    assert not synth._alias_passes("OTHER", contact, "low", [contact, other], chosen)
    assert passes(0.32)
    assert passes(0.47)
    assert not passes(0.31)
    assert not passes(0.48)
    assert passes(0.27, tier="low")
    assert not passes(0.28, tier="low")
    assert passes(0.40, other_score=0.25)
    assert not passes(0.40, other_score=0.26)
    assert passes(0.40, chosen_score=0.25)
    assert not passes(0.40, chosen_score=0.26)


def test_stranger_payee_skips_unacceptable_matches(monkeypatch):
    table = {
        ("C26", "CONTACT"): 0.26,
        ("A26", "ALIAS"): 0.26,
        ("E26", "EARLIER"): 0.26,
        ("FINAL", "CONTACT"): 0.25,
        ("FINAL", "ALIAS"): 0.25,
        ("FINAL", "EARLIER"): 0.25,
    }
    monkeypatch.setattr(synth, "trigram_similarity", lambda a, b: table.get((a, b), 0.0))
    fake = _OrderedCompany(["", "C26", "A26", "E26", "FINAL"])
    contact = synth.Contact("C-1", "Contact", "CONTACT")
    assert synth._stranger_payee(fake, [contact], ["ALIAS"], ["EARLIER"]) == "FINAL"


def test_memory_lines_split_remember_and_poison():
    strangers = tuple(
        (f"PAYER{index}", synth.Contact(f"C-{index}", f"Name {index}", f"PAYER{index}"))
        for index in range(6)
    )
    remember = synth._memory_lines(synth.MEMORY_SPEC, 0, strangers)
    expected = []
    for position, (payee, target) in enumerate(strangers):
        count = 1 if position < synth.MEMORY_SPEC.remember_once else 2
        expected.extend([("remember", payee, target)] * count)
    assert remember == expected
    for index in (1, 2):
        assert synth._memory_lines(synth.MEMORY_SPEC, index, strangers) == [
            ("poison", payee, target) for payee, target in strangers
        ]


def test_memory_contacts_person_boundary():
    spec = replace(synth.SPECS[0], contacts=1)
    contacts, people = synth._memory_contacts(spec, _FixedRandom(0.7, 1), _ContactFake())
    assert contacts[0].name == "PERSON NAME"
    assert people[contacts[0].id] is True

    contacts, people = synth._memory_contacts(spec, _FixedRandom(0.69, 1), _ContactFake())
    assert contacts[0].name == "COMPANY NAME"
    assert people[contacts[0].id] is False


def test_partial_quote_boundary():
    builder = synth._Builder(synth.SPECS[0])
    builder.make_contacts()
    builder.rng = _FixedRandom(0.5, synth.SPECS[0].seed)
    builder.partial()
    unquoted = builder.rows[-1]
    assert unquoted.reference in synth.GENERIC_REFERENCES

    builder = synth._Builder(synth.SPECS[0])
    builder.make_contacts()
    builder.rng = _FixedRandom(0.49, synth.SPECS[0].seed)
    builder.partial()
    quoted = builder.rows[-1]
    assert quoted.reference == quoted.invoices[0].id


def test_ensure_alias_lines_raises_on_shortfall():
    mspec = synth.MEMORY_SPEC
    spec = mspec.spec
    rng = random.Random(spec.seed)
    fake = Faker("en_NZ")
    fake.seed_instance(spec.seed)
    contacts, people = synth._memory_contacts(spec, rng, fake)
    aliases = synth._choose_aliases(mspec, contacts, people, rng, fake)
    strangers = synth._choose_strangers(mspec, contacts, aliases, rng, fake)
    builder = synth._PeriodBuilder(mspec, 0, contacts, aliases, strangers)
    synth._Builder.make_invoices_and_rows(builder)

    covered = {row.contact_id for row in builder.rows} & set(builder.alias_by_contact)
    missing = [cid for cid in builder.alias_by_contact if cid not in covered]
    assert missing
    donors = [
        row
        for row in builder.rows
        if row.case == "exact" and row.contact_id not in builder.alias_by_contact
    ]
    donor_ids = {id(row) for row in donors}
    builder.rows = [row for row in builder.rows if id(row) not in donor_ids]
    with pytest.raises(ValueError):
        builder.ensure_alias_lines()


def test_cli_synth_writes_business_c(tmp_path, capsys):
    from recon import cli

    cli.main(["synth", "--out", str(tmp_path)])
    written = json.loads((tmp_path / "business_C.json").read_text())
    assert [len(period["lines"]) for period in written["periods"]] == [
        len(period.lines) for period in synth.generate_memory().periods
    ]
    assert "P1 " in capsys.readouterr().out
