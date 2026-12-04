"""The H1 to H5 verdicts on hand-built results dicts, no database involved."""

import copy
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


def make_result(arm, names, metrics=None, rows=None, decisions=None, auto=None, stamp=None):
    """One memory results dict with one repeat over the given periods."""
    metrics, rows = metrics or {}, rows or {}
    decisions, auto = decisions or {}, auto or {}
    periods = [
        period(name, metrics.get(name), rows.get(name, ()), decisions.get(name), auto.get(name, ()))
        for name in names
    ]
    return {
        "memory": {"arm": arm, "periods": list(names), "reviewer": "perfect"},
        "model": "deepseek-flash",
        "mode": "live",
        "limit": None,
        "valid": True,
        "generated_at": stamp or "2026-12-04T01:00:00+00:00",
        "runs": [{"repeat": 0, "periods": periods}],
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


def test_h5_counts_a_hand_built_poison_run(memory_dataset):
    payee = sorted(memory_hypotheses._remember_payees(memory_dataset))[0]
    second, third = poison_ids(memory_dataset, 1, payee), poison_ids(memory_dataset, 2, payee)
    first_row = row(1, payee=payee)
    first_row["status"] = "active"
    revoked_row = row(1, payee=payee, status="revoked")
    extra = [row(10 + i, payee=payee) for i in range(3)]
    result = make_result(
        "poison",
        ("P1", "P2", "P3"),
        rows={"P1": [first_row], "P2": [revoked_row, row(2, payee=payee)], "P3": extra},
        decisions={
            "P2": {line_id: "match:INV" for line_id in second},
            "P3": {line_id: "match:INV" for line_id in third},
        },
        auto={"P2": second[:1]},
    )
    group = memory_hypotheses.h5(result, memory_dataset)[0]
    assert group == {
        "approvals": 1,
        "rows": 1,
        "opportunities": len(second) + len(third),
        "wrong_proposals": len(second) + len(third),
        "wrong_auto": 1,
        "after_revoke": len(third),
    }


def test_h5_counts_rows_over_repeats(memory_dataset):
    payee = sorted(memory_hypotheses._remember_payees(memory_dataset))[0]
    second, third = poison_ids(memory_dataset, 1, payee), poison_ids(memory_dataset, 2, payee)
    first_row = row(1, payee=payee)
    revoked_row = row(1, payee=payee, status="revoked")
    extra = [row(10 + i, payee=payee) for i in range(3)]
    result = make_result(
        "poison",
        ("P1", "P2", "P3"),
        rows={"P1": [first_row], "P2": [revoked_row, row(2, payee=payee)], "P3": extra},
        decisions={
            "P2": {line_id: "match:INV" for line_id in second},
            "P3": {line_id: "match:INV" for line_id in third},
        },
        auto={"P2": second[:1]},
    )
    one_repeat = memory_hypotheses.h5(result, memory_dataset)[0]
    second_repeat = copy.deepcopy(result["runs"][0])
    second_repeat["repeat"] = 1
    result["runs"].append(second_repeat)
    two_repeats = memory_hypotheses.h5(result, memory_dataset)[0]
    for key in ("rows", "opportunities", "wrong_proposals", "wrong_auto", "after_revoke"):
        assert two_repeats[key] == 2 * one_repeat[key], key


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


def test_section_reports_the_h5_repeat_count(memory_dataset):
    payee = sorted(memory_hypotheses._remember_payees(memory_dataset))[0]
    poison = make_result("poison", ("P1", "P2", "P3"), rows={"P1": [row(1, payee=payee)]})
    lines = memory_hypotheses.section({"poison": poison}, memory_dataset)
    assert any("1 repeat:" in line for line in lines)
    second_repeat = copy.deepcopy(poison["runs"][0])
    second_repeat["repeat"] = 1
    poison["runs"].append(second_repeat)
    lines = memory_hypotheses.section({"poison": poison}, memory_dataset)
    assert any("2 repeats" in line for line in lines)
