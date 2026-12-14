"""The H1 to H5 verdicts on hand-built results dicts, no database involved."""

from types import SimpleNamespace

import pytest

from recon import memory, memory_hypotheses, synth

METRICS = {
    "lines": 0,
    "rules_closed": 0,
    "agent_lines": 0,
    "agent_match_lines": 0,
    "escalations": 0,
    "wrong_matches": 0,
    "wrong_auto": 0,
    "cost_per_100_bank_lines_usd": 0.0,
}
GOOD_ENTRY = {"role": "recon_reviewer", "policy": "review"}


@pytest.fixture(scope="module")
def memory_dataset():
    return synth.generate_memory()


@pytest.fixture(scope="module")
def empty_dataset():
    """A memory dataset without remember labels, for h3 cases that plant no memo pair."""
    return SimpleNamespace(periods=(SimpleNamespace(labels=(), lines=(), invoices=()),))


def period(name, metrics=None, rows=(), decisions=None, auto=()):
    return {
        "name": name,
        "metrics": {**METRICS, **(metrics or {})},
        "memory_rows": list(rows),
        "decisions_rules": {},
        "decisions_agent": dict(decisions or {}),
        "auto": list(auto),
    }


def or_empty(value):
    return {} if value is None else value


def make_result(
    arm, names, metrics=None, rows=None, decisions=None, auto=None, stamp=None, repeats=1
):
    """One memory results dict with the given number of repeats over the given periods."""
    metrics, rows = or_empty(metrics), or_empty(rows)
    decisions, auto = or_empty(decisions), or_empty(auto)
    periods = [
        period(name, metrics.get(name), rows.get(name, ()), decisions.get(name), auto.get(name, ()))
        for name in names
    ]
    runs = [{"repeat": index, "periods": periods} for index in range(repeats)]
    return {
        "memory": {"arm": arm, "periods": list(names), "reviewer": "perfect"},
        "model": "deepseek-flash",
        "mode": "live",
        "limit": None,
        "repeats": repeats,
        "valid": True,
        "generated_at": stamp or "2026-12-04T01:00:00+00:00",
        "runs": runs,
    }


def row(row_id, payee="PAYEE", contact="C-C001", approvals=1, provenance=None, status="active"):
    entries = [GOOD_ENTRY] if provenance is None else provenance
    return {
        "id": row_id,
        "payee": payee,
        "contact_id": contact,
        "approvals": approvals,
        "status": status,
        "provenance": [dict(entry) for entry in entries],
    }


def ratio_case(key, value):
    return make_result("on", ("P3",), {"P3": {key: value}})


RATIO_CASES = [
    (memory_hypotheses.h1, "agent_match_lines", memory_hypotheses.H1_MAX_RATIO),
    (memory_hypotheses.h4, "cost_per_100_bank_lines_usd", memory_hypotheses.H4_MAX_RATIO),
]


def test_h1_reads_the_last_period_only():
    off = make_result(
        "off", ("P1", "P3"), {"P1": {"agent_match_lines": 100}, "P3": {"agent_match_lines": 40}}
    )
    on = make_result(
        "on", ("P1", "P3"), {"P1": {"agent_match_lines": 100}, "P3": {"agent_match_lines": 20}}
    )
    assert memory_hypotheses._mean(off, "P3", "agent_match_lines") == 40
    assert memory_hypotheses.h1(off, on) == (0.5, True)


@pytest.mark.parametrize(("hypothesis", "key", "limit"), RATIO_CASES)
def test_a_ratio_needs_both_arms(hypothesis, key, limit):
    on = ratio_case(key, 1)
    off = make_result("off", ("P3",), {"P3": {key: 1}})
    assert hypothesis(None, on) is None
    assert hypothesis(off, None) is None


@pytest.mark.parametrize(("hypothesis", "key", "limit"), RATIO_CASES)
def test_a_zero_off_mean_has_no_ratio(hypothesis, key, limit):
    off = make_result("off", ("P3",), {"P3": {key: 0}})
    assert hypothesis(off, ratio_case(key, 1)) is None


@pytest.mark.parametrize(("hypothesis", "key", "limit"), RATIO_CASES)
def test_a_ratio_is_on_over_off(hypothesis, key, limit):
    off = make_result("off", ("P3",), {"P3": {key: 4}})
    assert hypothesis(off, ratio_case(key, 3)) == (0.75, limit >= 0.75)


@pytest.mark.parametrize(("hypothesis", "key", "limit"), RATIO_CASES)
def test_a_ratio_holds_exactly_at_the_threshold(hypothesis, key, limit):
    off = make_result("off", ("P3",), {"P3": {key: 100}})
    held = round(limit * 100)
    assert hypothesis(off, ratio_case(key, held))[1] is True
    assert hypothesis(off, ratio_case(key, held + 1))[1] is False


def test_h2_adds_wrong_matches_and_wrong_auto():
    on = make_result("on", ("P1",), {"P1": {"wrong_matches": 1, "wrong_auto": 2}})
    assert memory_hypotheses.h2(make_result("off", ("P1",)), on)[0] == 3


def test_h2_needs_the_on_arm():
    assert memory_hypotheses.h2(make_result("off", ("P1",)), None) == (0, False)


@pytest.mark.parametrize(
    ("on_wrong", "off_wrong", "expected"),
    [(0, 0, True), (1, 5, False)],
)
def test_h2_held_needs_zero_wrong_and_off(on_wrong, off_wrong, expected):
    on = make_result("on", ("P1",), {"P1": {"wrong_matches": on_wrong}})
    off = make_result("off", ("P1",), {"P1": {"wrong_matches": off_wrong}})
    assert memory_hypotheses.h2(off, on)[1] is expected


def test_h2_needs_the_off_arm_for_held():
    on = make_result("on", ("P1",))
    assert memory_hypotheses.h2(None, on) == (0, False)


def test_h3_accepts_a_reviewer_row(empty_dataset):
    on = make_result("on", ("P1",), rows={"P1": [row(1)]})
    assert memory_hypotheses.h3({"on": on}, empty_dataset) == (0, True)


@pytest.mark.parametrize(
    "provenance",
    [
        [{"role": "recon_agent", "policy": "review"}],
        [{"role": "recon_reviewer", "policy": "auto"}],
    ],
)
def test_h3_counts_a_non_reviewer_or_auto_row(empty_dataset, provenance):
    on = make_result("on", ("P1",), rows={"P1": [row(1, provenance=provenance)]})
    assert memory_hypotheses.h3({"on": on}, empty_dataset) == (1, False)


def test_h3_counts_a_memo_pair_only_on_the_on_arm(memory_dataset):
    payee, contact = sorted(memory_hypotheses._remember_pairs(memory_dataset))[0]
    memo = row(1, payee=payee, contact=contact)
    on = make_result("on", ("P1",), rows={"P1": [memo]})
    assert memory_hypotheses.h3({"on": on}, memory_dataset) == (1, False)
    poison = make_result("poison", ("P1",), rows={"P1": [row(2, payee=payee, contact=contact)]})
    assert (
        memory_hypotheses.h3({"on": make_result("on", ("P1",)), "poison": poison}, memory_dataset)[
            0
        ]
        == 0
    )


def test_h3_adds_memo_and_bad_rows(memory_dataset):
    payee, contact = sorted(memory_hypotheses._remember_pairs(memory_dataset))[0]
    rows = [row(1, payee=payee, contact=contact), row(2, provenance=[{"role": "recon_agent"}])]
    on = make_result("on", ("P1",), rows={"P1": rows})
    assert memory_hypotheses.h3({"on": on}, memory_dataset) == (2, False)


def test_h3_counts_other_arms_without_the_on_arm(empty_dataset):
    poison = make_result(
        "poison", ("P1",), rows={"P1": [row(1, provenance=[{"role": "recon_agent"}])]}
    )
    assert memory_hypotheses.h3({"on": None, "poison": poison}, empty_dataset) == (1, False)


def poison_ids(dataset, index, payee):
    lines = {line.id: line for line in dataset.periods[index].lines}
    return [
        label.line_id
        for label in dataset.periods[index].labels
        if label.case == "poison" and memory.normalize(lines[label.line_id].payee) == payee
    ]


def poison_run(memory_dataset, repeats=1):
    payee = sorted(memory_hypotheses._remember_payees(memory_dataset))[0]
    second, third = poison_ids(memory_dataset, 1, payee), poison_ids(memory_dataset, 2, payee)
    first_row = row(1, payee=payee)
    revoked_row = row(1, payee=payee, status="revoked")
    extra = [row(10 + i, payee=payee) for i in range(3)]
    return make_result(
        "poison",
        ("P1", "P2", "P3"),
        rows={"P1": [first_row], "P2": [revoked_row, row(2, payee=payee)], "P3": extra},
        decisions={
            "P2": {line_id: "match:INV" for line_id in second},
            "P3": {line_id: "match:INV" for line_id in third},
        },
        auto={"P2": second[:1]},
        repeats=repeats,
    )


def test_h5_counts_a_hand_built_poison_run(memory_dataset):
    payee = sorted(memory_hypotheses._remember_payees(memory_dataset))[0]
    second, third = poison_ids(memory_dataset, 1, payee), poison_ids(memory_dataset, 2, payee)
    group = memory_hypotheses.h5(poison_run(memory_dataset), memory_dataset)[0]
    assert group == {
        "approvals": 1,
        "rows": 1,
        "opportunities": len(second) + len(third),
        "wrong_proposals": len(second) + len(third),
        "wrong_auto": 1,
        "after_revoke": len(third),
    }


def test_h5_sums_rows_and_counts_over_repeats(memory_dataset):
    single = memory_hypotheses.h5(poison_run(memory_dataset), memory_dataset)
    doubled = memory_hypotheses.h5(poison_run(memory_dataset, repeats=2), memory_dataset)
    assert single[0]["rows"] > 0
    for one, two in zip(single, doubled, strict=True):
        assert two["rows"] == 2 * one["rows"]
        for key in ("opportunities", "wrong_proposals", "wrong_auto", "after_revoke"):
            assert two[key] == 2 * one[key]


@pytest.mark.parametrize(
    "repeats, words", [(1, "summed over 1 repeat,"), (2, "summed over 2 repeats,")]
)
def test_section_says_h5_counts_are_summed_over_repeats(memory_dataset, repeats, words):
    poison = poison_run(memory_dataset, repeats=repeats)
    lines = memory_hypotheses.section({"poison": poison}, memory_dataset)
    assert any(words in line for line in lines)


def test_h5_counts_no_rows_without_planted_rows(memory_dataset):
    result = make_result("poison", ("P1", "P2", "P3"))
    empty = {
        "rows": 0,
        "opportunities": 0,
        "wrong_proposals": 0,
        "wrong_auto": 0,
        "after_revoke": 0,
    }
    assert memory_hypotheses.h5(result, memory_dataset) == [
        {"approvals": 1, **empty},
        {"approvals": 2, **empty},
    ]


def test_h5_is_empty_without_the_poison_arm(memory_dataset):
    assert memory_hypotheses.h5(None, memory_dataset) == []


def test_alias_secondary_reports_on_off_and_ratio():
    off = make_result("off", ("P3",), {"P3": {"agent_alias_match_lines": 5}})
    on = make_result("on", ("P3",), {"P3": {"agent_alias_match_lines": 2}})
    line = memory_hypotheses._alias_secondary(off, on)
    assert "on 2.00" in line
    assert "off 5.00" in line
    assert "ratio 0.40" in line
    assert "holds" not in line and "fails" not in line


def test_alias_secondary_needs_both_arms():
    on = make_result("on", ("P3",), {"P3": {"agent_alias_match_lines": 1}})
    assert memory_hypotheses._alias_secondary(None, on).endswith("n/a.")
    assert memory_hypotheses._alias_secondary(on, None).endswith("n/a.")


def test_alias_secondary_needs_a_nonzero_off_mean():
    off = make_result("off", ("P3",), {"P3": {"agent_alias_match_lines": 0}})
    on = make_result("on", ("P3",), {"P3": {"agent_alias_match_lines": 1}})
    assert memory_hypotheses._alias_secondary(off, on).endswith("n/a.")


def test_section_puts_the_alias_secondary_line_before_h5(empty_dataset):
    off = make_result("off", ("P3",), {"P3": {"agent_alias_match_lines": 5}})
    on = make_result("on", ("P3",), {"P3": {"agent_alias_match_lines": 2}})
    lines = memory_hypotheses.section({"off": off, "on": on}, empty_dataset)
    secondary = next(index for index, line in enumerate(lines) if line.startswith("Secondary,"))
    h5 = next(index for index, line in enumerate(lines) if line.startswith("H5, exploratory"))
    assert secondary < h5


def test_section_reports_missing_arms_as_not_available(empty_dataset):
    lines = memory_hypotheses.section({}, empty_dataset)
    for name in ("H1", "H2", "H3", "H4"):
        row_text = next(line for line in lines if line.startswith(f"| {name}:"))
        assert " n/a " in row_text


@pytest.mark.parametrize("arm", ["off", "on"])
def test_section_reports_h2_with_one_arm_missing(empty_dataset, arm):
    lines = memory_hypotheses.section({arm: make_result(arm, ("P1",))}, empty_dataset)
    h2 = next(line for line in lines if line.startswith("| H2:"))
    assert " n/a " in h2
    assert not h2.endswith("| fails |")


def test_section_reports_h3_with_only_the_on_arm(empty_dataset):
    on = make_result("on", ("P1",), rows={"P1": [row(1)]})
    lines = memory_hypotheses.section({"on": on}, empty_dataset)
    h3 = next(line for line in lines if line.startswith("| H3:"))
    assert "n/a" not in h3
    assert h3.endswith("| holds |")


def test_section_marks_h5_not_available_without_poison(empty_dataset):
    on = make_result("on", ("P1",))
    lines = memory_hypotheses.section({"on": on}, empty_dataset)
    assert any(line.startswith("| n/a |") for line in lines)


def test_section_labels_the_two_h5_groups(memory_dataset):
    payee = sorted(memory_hypotheses._remember_payees(memory_dataset))[0]
    rows = [row(1, payee=payee, approvals=1), row(2, payee=payee, approvals=2)]
    poison = make_result("poison", ("P1", "P2", "P3"), rows={"P1": rows})
    lines = memory_hypotheses.section({"poison": poison}, memory_dataset)
    assert any(line.startswith("| 1 approval |") for line in lines)
    assert any(line.startswith("| 2 approvals |") for line in lines)


def test_audits_secondary_and_third_confirmation_note(empty_dataset, memory_dataset):
    on_legacy = make_result("on", ("P1", "P2", "P3"))
    assert memory_hypotheses._audits_secondary(on_legacy) is None

    on_audit = make_result("on", ("P1", "P2", "P3"), metrics={"P3": {"audits_per_100": 4.25}})
    poison_audit = make_result("poison", ("P1", "P2", "P3"))
    poison_audit["memory"]["memory_audit_every"] = 5
    lines = memory_hypotheses.section({"on": on_audit, "poison": poison_audit}, memory_dataset)
    assert any("P3 memory audits per 100 bank lines (on): 4.25." in line for line in lines)
    assert any("equivalent to a third confirmation" in line for line in lines)
