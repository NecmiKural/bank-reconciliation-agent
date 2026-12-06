"""Unit tests for business C generator helpers, using crafted inputs."""

import json
import random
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


def kind_candidates(name, kind, is_person):
    payee = synth.payee_descriptor(name)
    return synth._alias_kind_candidates(
        synth.Contact("C-1", name, payee), kind, is_person, _FixedCompany()
    )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Anna Smith", ["SMITH A"]),
        ("Te Koha Allen", ["ALLEN T"]),
        ("Melissa Gilmore-Higgins", ["GILMORE HIGGINS M"]),
        ("Ngaire Featherstonehaugh-Montgomery", ["FEATHERSTONEHAUGH MO"]),
        ("Smith", []),
    ],
)
def test_a_surname_first_alias_puts_the_last_name_token_first(name, expected):
    assert kind_candidates(name, "surname_first", True) == expected
    assert kind_candidates(name, "surname_first", False) == []


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Alpha Beta Limited", ["AB LIMITED"]),
        ("Holmes, Webb and Williams", ["HWA WILLIAMS"]),
        ("Alpha Limited", []),
        ("Smith, Jones and Co", []),
        ("Alpha, Beta and Gammaconsolidatedholdings", ["ABA GAMMACONSOLIDATE"]),
    ],
)
def test_an_initials_alias_comes_from_the_full_company_name(name, expected):
    assert kind_candidates(name, "initials", False) == expected
    assert kind_candidates(name, "initials", True) == []


def test_squashed_and_trading_candidates():
    name = "Oliver, O'Leary and Jackson"
    squashed = synth.payee_descriptor(name).replace(" ", "")
    assert kind_candidates(name, "squashed", False) == [squashed[:n] for n in (12, 11, 10, 9, 8)]
    assert kind_candidates(name, "trading", False) == ["TRADING NAME"] * 5


class _Names:
    def __init__(self, names):
        self.names = list(names)

    def name(self):
        return self.names.pop(0)


def test_first_unused_company_skips_people_and_used_contacts():
    person = synth.Contact("C-1", "Anna Smith", "ANNA SMITH")
    used_company = synth.Contact("C-2", "Alpha Limited", "ALPHA LIMITED")
    company = synth.Contact("C-3", "Beta Limited", "BETA LIMITED")
    people = {"C-1": True, "C-2": False, "C-3": False}
    order = [person, used_company, company]
    assert synth._first_unused_company(order, {"C-2"}, people) == company
    assert synth._first_unused_company(order, {"C-2", "C-3"}, people) is None


def test_payee_clear_thresholds(monkeypatch):
    contact = synth.Contact("C-1", "Own", "OWN")
    other = synth.Contact("C-2", "Other", "OTHER")
    table = {}
    monkeypatch.setattr(synth, "trigram_similarity", lambda a, b: table.get((a, b), 0.0))

    def clear(other_score=0.0, chosen_score=0.0):
        table.clear()
        table["NEW", "OTHER"] = other_score
        table["NEW", "CHOSEN"] = chosen_score
        return synth._payee_clear("NEW", contact, [contact, other], ["CHOSEN"])

    assert clear()
    assert clear(other_score=0.25)
    assert not clear(other_score=0.26)
    assert clear(chosen_score=0.25)
    assert not clear(chosen_score=0.26)
    assert not synth._payee_clear("OTHER", contact, [contact, other], [])
    assert synth._payee_clear("OWN", contact, [contact, other], [])


def test_a_drawn_surname_alias_is_checked_against_the_other_contacts():
    target = synth.Contact("C-1", "Zeta Holdings", "ZETA HOLDINGS")
    other = synth.Contact("C-2", "Kim Boyce", "KIM BOYCE")
    contacts = [target, other]
    order = [target, other]
    names = _Names(["Katrina Boyce", "Campbell Reid"])
    drawn, alias = synth._draw_alias(
        order, {"C-2"}, "mid", contacts, {"C-1": False, "C-2": True}, names, []
    )
    # BOYCE K is too close to the other contact KIM BOYCE, so the second name is taken
    assert synth.trigram_similarity("BOYCE K", "KIM BOYCE") > 0.25
    assert alias == "REID C"
    assert drawn == synth.Contact("C-1", "Campbell Reid", "CAMPBELL REID")
    assert contacts == [drawn, other] and order == [drawn, other]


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


@pytest.mark.parametrize("aliases", [len(synth.ALIAS_ROTATION) - 1, len(synth.ALIAS_ROTATION) + 1])
def test_choose_aliases_refuses_a_count_the_rotation_lacks(aliases):
    mspec = replace(synth.MEMORY_SPEC, aliases=aliases)
    spec = mspec.spec
    rng = random.Random(spec.seed)
    fake = Faker("en_NZ")
    fake.seed_instance(spec.seed)
    contacts, people = synth._memory_contacts(spec, rng, fake)
    slots = len(synth.ALIAS_ROTATION)
    message = rf"{aliases} aliases but ALIAS_ROTATION has {slots} slots"
    with pytest.raises(ValueError, match=message):
        synth._choose_aliases(mspec, contacts, people, rng, fake)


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
