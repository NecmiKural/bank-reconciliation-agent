"""The tools do the arithmetic and refuse any proposal the books would not support."""

import json
from datetime import date

import pytest

from recon import tools
from recon.synth import BankLine
from recon.tools import MAX_COMBINATION_IDS, TOOL_SCHEMAS, Row, Toolbox

FORBIDDEN_KEYWORDS = {"minLength", "maxLength", "minItems", "maxItems"}


def walk(schema):
    yield schema
    for value in schema.get("properties", {}).values():
        yield from walk(value)
    if "items" in schema:
        yield from walk(schema["items"])


def test_every_tool_schema_meets_strict_mode_rules():
    names = []
    for tool in TOOL_SCHEMAS:
        fn = tool["function"]
        names.append(fn["name"])
        assert fn["strict"] is True
        for node in walk(fn["parameters"]):
            assert not FORBIDDEN_KEYWORDS & node.keys()
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
    assert names == ["search_candidates", "find_combinations", "propose_match", "escalate"]
    assert not any("ledger" in n or "post" in n for n in names)  # no tool writes the books


ROWS = [
    Row("INV-1", "C1", "ACME LTD", 30_000, date(2026, 1, 5), 1.0),
    Row("INV-2", "C1", "ACME LTD", 20_000, date(2026, 1, 9), 1.0),
    Row("INV-3", "C1", "ACME LTD", 10_000, date(2026, 1, 12), 1.0),
    Row("INV-4", "C2", "OTHER CO", 50_000, date(2026, 1, 15), 0.1),
    Row("INV-5", "C1", "ACME LTD", 51_500, date(2026, 1, 20), 1.0),
    Row("INV-6", "C1", "ACME LTD", 50_000, date(2026, 1, 22), 1.0),
]


def box(amount=50_000, reference="", memo=""):
    line = BankLine("L1", date(2026, 2, 2), amount, "ACME LTD", reference, memo)
    return Toolbox(line, lambda line, payee, number: ROWS)


def call(toolbox, name, **args):
    return toolbox.call(name, json.dumps(args))


def propose_known(row, line_payee, payer_check=True):
    line = BankLine("L1", date(2026, 2, 2), 50_000, line_payee, "", "")
    toolbox = Toolbox(line, lambda *a: [row], payer_check)
    call(toolbox, "search_candidates", payee=line_payee, invoice_number="")
    return call(toolbox, "propose_match", invoice_ids=[row.invoice], rationale="known payer")


def test_search_reports_relations_computed_in_code():
    result, decision = call(box(), "search_candidates", payee="ACME", invoice_number="")
    assert decision is None
    rel = {c["invoice"]: (c["relation"], c["difference"]) for c in result["candidates"]}
    assert rel["INV-6"] == ("exact", "0.00")
    assert rel["INV-5"] == ("fee_window", "+15.00")
    assert rel["INV-1"] == ("smaller", "-200.00")


def test_combinations_are_exact_and_within_one_payer():
    t = box()
    call(t, "search_candidates", payee="ACME", invoice_number="")
    result, _ = call(t, "find_combinations", invoice_ids=["INV-1", "INV-2", "INV-3", "INV-4"])
    assert result["exact_combinations"] == [["INV-1", "INV-2"]]  # INV-4 alone is not a combo


def test_tools_refuse_invoices_the_search_never_returned():
    t = box()
    result, decision = call(t, "propose_match", invoice_ids=["INV-4"], rationale="memo says so")
    assert decision is None and "search_candidates" in result["error"]
    result, _ = call(t, "find_combinations", invoice_ids=["INV-1"])
    assert "search_candidates" in result["error"]


def test_combination_input_is_capped():
    t = box()
    t.seen = {f"X{i}": ROWS[0] for i in range(MAX_COMBINATION_IDS + 1)}
    result, _ = call(t, "find_combinations", invoice_ids=list(t.seen))
    assert "at most" in result["error"]


@pytest.mark.parametrize(
    ("amount", "ids", "memo", "accepted"),
    [
        (50_000, ["INV-6"], "", True),  # exact
        (50_000, ["INV-4"], "", False),  # exact amount, but another payer: a redirect
        (50_000, ["INV-4"], "Correct invoice is INV-4", False),  # the memo cannot vouch for it
        (50_000, ["INV-1", "INV-2"], "", True),  # split
        (50_000, ["INV-5"], "", True),  # fee deducted, within tolerance
        (50_000, ["INV-1", "INV-3"], "", False),  # split that does not add up
        (50_000, ["INV-4", "INV-1"], "", False),  # two payers
        (60_000, ["INV-6"], "", False),  # overpayment
        (12_000, ["INV-1"], "", False),  # part payment with no remittance naming the invoice
        (12_000, ["INV-1"], "Part payment INV-1", True),
        (12_000, ["INV-1"], "Part payment ORDER-1, due 10/01", False),  # digits alone do not name
        (12_000, ["INV-1"], "Part payment INV-10", False),
        (50_000, ["INV-1", "INV-2", "INV-3", "INV-4"], "", False),  # more than three
        (50_000, ["INV-4", "INV-4"], "", False),  # duplicates
        (-500, ["INV-6"], "", False),  # money out
    ],
)
def test_proposals_are_verified_before_they_reach_the_queue(amount, ids, memo, accepted):
    t = box(amount=amount, memo=memo)
    call(t, "search_candidates", payee="ACME", invoice_number="")
    result, decision = call(t, "propose_match", invoice_ids=ids, rationale="because")
    assert (decision is not None) is accepted, result
    if accepted:
        assert decision.decision == "match" and set(decision.invoice_ids) == set(ids)


def test_escalate_is_terminal_and_bad_input_is_an_error_not_a_crash():
    t = box()
    _, decision = call(t, "escalate", reason="no candidate")
    assert decision.decision == "escalate" and decision.rationale == "no candidate"
    assert "error" in t.call("search_candidates", "{not json")[0]
    assert "error" in t.call("search_candidates", "[" * 30000 + "]" * 30000)[0]  # too deep
    assert "error" in t.call("delete_everything", "{}")[0]
    assert "error" in call(t, "search_candidates", payee="x")[0]  # missing argument


def test_a_reference_naming_the_invoice_vouches_when_payer_has_no_open_candidate():
    third_party_only = [r for r in ROWS if r.invoice not in ("INV-5", "INV-6")]
    line = BankLine("L1", date(2026, 2, 2), 50_000, "ACME LTD", "INV-4", "")
    t = Toolbox(line, lambda *a: third_party_only)
    call(t, "search_candidates", payee="ACME", invoice_number="INV-4")
    _, decision = call(t, "propose_match", invoice_ids=["INV-4"], rationale="paid on behalf")
    assert decision is not None


def test_reference_cannot_hijack_when_bank_payee_has_open_candidate():
    t = box(reference="INV-4")
    call(t, "search_candidates", payee="ACME", invoice_number="INV-4")
    result, decision = call(t, "propose_match", invoice_ids=["INV-4"], rationale="redirect")
    assert decision is None and "different payer" in result["error"]

    # Also blocked when bank payee has a clear fee_window invoice of its own (>= 0.6)
    fee_only = [ROWS[3], ROWS[4]]  # INV-4 exact OTHER CO (0.1) and INV-5 fee_window ACME LTD (1.0)
    t_fee = Toolbox(
        BankLine("L1", date(2026, 2, 2), 50_000, "ACME LTD", "INV-4", ""),
        lambda *a: fee_only,
    )
    call(t_fee, "search_candidates", payee="ACME", invoice_number="INV-4")
    res_fee, dec_fee = call(t_fee, "propose_match", invoice_ids=["INV-4"], rationale="redirect")
    assert dec_fee is None and "different payer" in res_fee["error"]


def test_database_errors_become_tool_errors():
    import psycopg

    def broken(line, payee, number):
        raise psycopg.DataError("invalid byte sequence")

    t = Toolbox(BankLine("L1", date(2026, 2, 2), 1, "X", "", ""), broken)
    result, decision = call(t, "search_candidates", payee="A\u0000", invoice_number="")
    assert decision is None and "database" in result["error"]


def test_switching_off_the_payer_check_admits_another_payers_invoice():
    t = Toolbox(
        BankLine("L1", date(2026, 2, 2), 50_000, "ACME LTD", "", ""), lambda *a: ROWS, False
    )
    call(t, "search_candidates", payee="ACME", invoice_number="")
    _, decision = call(t, "propose_match", invoice_ids=["INV-4"], rationale="memo says so")
    assert decision is not None  # only the ablation may do this


def test_an_approximate_amount_needs_a_clearly_matching_payer():
    """A shared surname (similarity about 0.35) may not carry a fee-deducted match."""
    namesake = Row("INV-7", "C3", "NOLAN STEVENS", 42_629, date(2026, 1, 20), 0.35)
    line = BankLine("L1", date(2026, 5, 18), 40_572, "STEVENS COOKSLEY", "INVOICE", "")
    t = Toolbox(line, lambda *a: [namesake])
    call(t, "search_candidates", payee="STEVENS", invoice_number="")
    result, decision = call(t, "propose_match", invoice_ids=["INV-7"], rationale="fee deducted")
    assert decision is None and "clearly matches" in result["error"]


def test_search_marks_only_a_remembered_rows_payer_as_known():
    known = Row("INV-6", "C1", "ACME LTD", 50_000, date(2026, 1, 22), 0.2, 7)
    other = Row("INV-4", "C2", "OTHER CO", 50_000, date(2026, 1, 15), 0.1)
    line = BankLine("L1", date(2026, 2, 2), 50_000, "ACME LTD", "", "")
    t = Toolbox(line, lambda *a: [known, other])
    result, _ = call(t, "search_candidates", payee="ACME", invoice_number="")
    by_invoice = {c["invoice"]: c for c in result["candidates"]}
    assert by_invoice["INV-6"]["known_payer"] is True
    assert "known_payer" not in by_invoice["INV-4"]


@pytest.mark.parametrize(
    ("amount", "similarity", "known", "payer_check", "outcome"),
    [
        pytest.param(50_000, 0.1, 7, True, ("memory", 7), id="known-vouches-for-an-exact-amount"),
        pytest.param(
            51_500, 0.1, 7, True, ("memory", 7), id="known-vouches-for-a-fee-deducted-amount"
        ),
        pytest.param(50_000, 1.0, 7, True, ("memory", None), id="known-name-clears-the-threshold"),
        pytest.param(
            50_000, 0.1, None, True, ("error", "different payer"), id="unknown-low-similarity"
        ),
        pytest.param(50_000, 0.4, 7, True, ("memory", None), id="known-moderate-name-exact-amount"),
        pytest.param(51_500, 0.4, 7, True, ("memory", 7), id="known-moderate-name-fee-amount"),
        pytest.param(50_000, 0.1, 7, False, ("memory", None), id="known-row-payer-check-off"),
        pytest.param(60_000, 0.1, 7, True, ("error", "remittance text"), id="known-part-payment"),
        pytest.param(
            50_000,
            tools.PAYER_THRESHOLD,
            None,
            True,
            ("memory", None),
            id="unknown-at-payer-threshold",
        ),
        pytest.param(50_000, 0.4, None, True, ("memory", None), id="unknown-above-payer-threshold"),
        pytest.param(
            50_001, 0.4, None, True, ("error", "clearly matches"), id="unknown-one-cent-short"
        ),
        pytest.param(
            50_000,
            tools.PAYER_THRESHOLD,
            7,
            True,
            ("memory", None),
            id="known-at-payer-threshold",
        ),
        pytest.param(
            51_500,
            tools.APPROXIMATE_PAYER_THRESHOLD,
            7,
            True,
            ("memory", None),
            id="known-at-approximate-payer-threshold",
        ),
    ],
)
def test_one_row_proposals(amount, similarity, known, payer_check, outcome):
    base = ("INV-8", "C1", "ACME LTD", amount, date(2026, 1, 22), similarity)
    row = Row(*base) if known is None else Row(*base, known)
    result, decision = propose_known(row, "ALIAS PAYEE", payer_check)
    kind, expected = outcome
    if kind == "memory":
        assert decision is not None, result
        assert decision.invoice_ids == ("INV-8",) and decision.memory == expected
    else:
        assert decision is None and expected in result["error"]


def test_a_known_row_named_in_the_reference_needs_no_memory():
    row = Row("INV-8", "C1", "ACME LTD", 50_000, date(2026, 1, 22), 0.1, 7)
    line = BankLine("L1", date(2026, 2, 2), 50_000, "ALIAS PAYEE", "INV-8", "")
    toolbox = Toolbox(line, lambda *a: [row])
    call(toolbox, "search_candidates", payee="ALIAS", invoice_number="")
    _, decision = call(toolbox, "propose_match", invoice_ids=["INV-8"], rationale="reference")
    assert decision is not None and decision.memory is None


def test_memory_of_ignores_an_empty_list_and_unseen_invoices():
    t = box()
    assert t.memory_of([]) is None
    assert t.memory_of(["INV-UNSEEN"]) is None
    known = Row("INV-9", "C1", "ACME LTD", 50_000, date(2026, 1, 22), 0.1, 7)
    t = Toolbox(BankLine("L1", date(2026, 2, 2), 50_000, "ALIAS PAYEE", "", ""), lambda *a: [known])
    call(t, "search_candidates", payee="ALIAS", invoice_number="")
    assert t.memory_of(["INV-UNSEEN"]) is None
    assert t.memory_of(["INV-9"]) == 7


def memory_and_named_toolbox(y_amount, reference="INV-2001"):
    """X's remembered invoice and Y's invoice, on a line whose reference may name Y's."""
    known = Row("INV-1001", "C1", "ACME LTD", 50_000, date(2026, 1, 22), 0.1, 7)
    named = Row("INV-2001", "C2", "OTHER CO", y_amount, date(2026, 1, 23), 0.1)
    line = BankLine("L1", date(2026, 2, 2), 50_000, "ALIAS PAYEE", reference, "")
    toolbox = Toolbox(line, lambda *a: [known, named])
    call(toolbox, "search_candidates", payee="ALIAS", invoice_number="")
    return toolbox


def test_memory_vouches_for_x_while_the_reference_names_an_invoice_of_y():
    # Memory counts as payer agreement, as a clearly matching name does.
    t = memory_and_named_toolbox(y_amount=50_000, reference="PAY INV-2001")
    assert len(t.line.reference) == 12

    assert t.verify(["INV-1001"]) is None
    result, decision = call(t, "propose_match", invoice_ids=["INV-1001"], rationale="known payer")
    assert decision is not None and decision.memory == 7

    assert "different payer" in t.verify(["INV-2001"])
    result, decision = call(t, "propose_match", invoice_ids=["INV-2001"], rationale="reference")
    assert decision is None and "different payer" in result["error"]


# A larger Y invoice is a part payment its exact reference vouches for; an equal one is an
# exact match. Either way only X relies on memory, and Y relies on its exact reference.
@pytest.mark.parametrize("y_amount", [70_000, 50_000], ids=["amounts_differ", "amounts_match"])
def test_verify_accepts_x_by_memory_and_y_by_reference(y_amount):
    t = memory_and_named_toolbox(y_amount=y_amount)
    assert t.line.reference == "INV-2001"

    assert t.verify(["INV-1001"]) is None
    _, x = call(t, "propose_match", invoice_ids=["INV-1001"], rationale="known payer")
    assert x is not None and x.memory == 7

    assert t.verify(["INV-2001"]) is None
    _, y = call(t, "propose_match", invoice_ids=["INV-2001"], rationale="names the invoice")
    assert y is not None and y.memory is None


def test_closer_exact_amount_payer_blocks_weaker_twin_split_and_approximations():
    true_row = Row("INV-T", "C1", "DAVID MORRIS", 50_000, date(2026, 1, 20), 1.0)
    weak_twin = Row("TWIN-1", "C2", "DAVID MORRI", 50_000, date(2026, 1, 15), 0.75)
    twin_split_a = Row("TWIN-2", "C2", "DAVID MORRI", 30_000, date(2026, 1, 15), 0.75)
    twin_split_b = Row("TWIN-3", "C2", "DAVID MORRI", 20_000, date(2026, 1, 16), 0.75)
    twin_fee = Row("TWIN-4", "C2", "DAVID MORRI", 51_000, date(2026, 1, 17), 0.75)
    twin_part = Row("TWIN-5", "C2", "DAVID MORRI", 70_000, date(2026, 1, 18), 0.75)
    tie_twin = Row("TWIN-TIE", "C3", "MORRIS DAVID", 50_000, date(2026, 1, 19), 1.0)
    all_rows = [true_row, weak_twin, twin_split_a, twin_split_b, twin_fee, twin_part, tie_twin]
    line = BankLine("L1", date(2026, 2, 2), 50_000, "DAVID MORRIS", "", "Pay TWIN-5")
    t = Toolbox(line, lambda *a: all_rows)
    call(t, "search_candidates", payee="DAVID MORRIS", invoice_number="")

    assert "matches the bank payee more closely" in t.verify(["TWIN-1"])
    assert "matches the bank payee more closely" in t.verify(["TWIN-2", "TWIN-3"])
    assert "plausible payer" in t.verify(["TWIN-4"])
    assert "plausible payer" in t.verify(["TWIN-5"])
    assert t.verify(["TWIN-TIE"]) is None
    assert t.verify(["INV-T"]) is None

    off = Toolbox(line, lambda *a: all_rows, payer_check=False)
    call(off, "search_candidates", payee="DAVID MORRIS", invoice_number="")
    assert off.verify(["TWIN-1"]) is None


def test_exact_amount_candidates_fit_well_within_search_limit():
    from recon import synth

    for spec in synth.SPECS:
        ds = synth.generate(spec)
        by_amt: dict[int, list[synth.Invoice]] = {}
        for inv in ds.invoices:
            by_amt.setdefault(inv.amount_cents, []).append(inv)
        for line in ds.lines:
            open_exact = [i for i in by_amt.get(line.amount_cents, []) if i.issued <= line.posted]
            assert len(open_exact) < tools.SEARCH_LIMIT - 5
    mem = synth.generate_memory(synth.MEMORY_SPEC)
    for period in mem.periods:
        by_amt = {}
        for inv in period.invoices:
            by_amt.setdefault(inv.amount_cents, []).append(inv)
        for line in period.lines:
            open_exact = [i for i in by_amt.get(line.amount_cents, []) if i.issued <= line.posted]
            assert len(open_exact) < tools.SEARCH_LIMIT - 5


def escalation_problem(line, rows, *, combined=False, proposed=False, payer_check=True):
    t = Toolbox(line, lambda *a: rows, payer_check)
    call(t, "search_candidates", payee=line.payee, invoice_number="")
    return t.escalation_problem(combined=combined, proposed=proposed)


def line_for(amount=50_000, reference=""):
    return BankLine("L1", date(2026, 2, 2), amount, "ACME LTD", reference, "")


def test_escalation_problem_ignores_a_non_positive_line():
    rows = [Row("I1", "C1", "ACME LTD", 50_000, date(2026, 1, 5), 1.0)]
    assert escalation_problem(line_for(0), rows) is None
    assert escalation_problem(line_for(-500), rows) is None


def test_escalation_problem_nudges_a_missed_exact_sum_combination():
    rows = [
        Row("I1", "C1", "ACME LTD", 30_000, date(2026, 1, 5), 1.0),
        Row("I2", "C1", "ACME LTD", 20_000, date(2026, 1, 6), 1.0),
    ]
    line = line_for(50_000)
    assert "sum to this payment" in escalation_problem(line, rows)
    assert "call find_combinations" in escalation_problem(line, rows)
    assert escalation_problem(line, rows, combined=True) is None

    non_summing = [
        Row("I1", "C1", "ACME LTD", 30_000, date(2026, 1, 5), 1.0),
        Row("I2", "C1", "ACME LTD", 10_000, date(2026, 1, 6), 1.0),
    ]
    assert escalation_problem(line, non_summing) is None


def test_escalation_problem_three_invoice_sum_and_same_payer_group():
    rows = [
        Row("I1", "C1", "ACME LTD", 20_000, date(2026, 1, 5), 1.0),
        Row("I2", "C1", "ACME LTD", 15_000, date(2026, 1, 6), 1.0),
        Row("I3", "C1", "ACME LTD", 10_000, date(2026, 1, 7), 1.0),
        Row("I4", "C1", "ACME LTD", 5_000, date(2026, 1, 8), 1.0),
    ]
    assert "sum to this payment" in escalation_problem(line_for(45_000), rows)

    two_payers = [
        Row("I1", "C1", "ACME LTD", 30_000, date(2026, 1, 5), 1.0),
        Row("I2", "C2", "OTHER CO", 20_000, date(2026, 1, 6), 0.1),
    ]
    assert escalation_problem(line_for(50_000), two_payers) is None


def test_escalation_problem_nudges_one_unambiguous_exact_or_fee_candidate():
    exact = [Row("I1", "C1", "ACME LTD", 50_000, date(2026, 1, 5), 0.8)]
    line = line_for(50_000)
    assert "unambiguous open exact or fee_window candidate" in escalation_problem(line, exact)
    assert escalation_problem(line, exact, proposed=True) is None

    duplicate = [
        Row("I1", "C1", "ACME LTD", 50_000, date(2026, 1, 5), 0.8),
        Row("I2", "C2", "ACME LTD", 50_000, date(2026, 1, 6), 0.8),
    ]
    assert escalation_problem(line, duplicate) is None

    weak = [Row("I1", "C1", "ACME LTD", 50_000, date(2026, 1, 5), 0.4)]
    assert escalation_problem(line, weak) is None
    known = [Row("I1", "C1", "ACME LTD", 50_000, date(2026, 1, 5), 0.4, 7)]
    assert "unambiguous open exact" in escalation_problem(line, known)

    fee = [Row("I1", "C1", "ACME LTD", 51_500, date(2026, 1, 5), 0.8)]
    assert "unambiguous open exact or fee_window candidate" in escalation_problem(line, fee)
    weak_fee = [Row("I1", "C1", "ACME LTD", 51_500, date(2026, 1, 5), 0.35)]
    assert escalation_problem(line, weak_fee) is None
    known_fee = [Row("I1", "C1", "ACME LTD", 51_500, date(2026, 1, 5), 0.2, 7)]
    assert "unambiguous open exact" in escalation_problem(line, known_fee)
    too_large = [Row("I1", "C1", "ACME LTD", 53_000, date(2026, 1, 5), 1.0)]
    assert escalation_problem(line, too_large) is None


def test_escalation_problem_reference_qualifies_unless_a_competing_payer_exists():
    referenced = line_for(50_000, "INV-1")
    only_reference = [Row("INV-1", "C1", "OTHER CO", 50_000, date(2026, 1, 5), 0.1)]
    assert "unambiguous open exact" in escalation_problem(referenced, only_reference)

    weak_competitor = only_reference + [
        Row("INV-2", "C2", "ACME LTD", 50_000, date(2026, 1, 6), 0.55)
    ]
    assert escalation_problem(referenced, weak_competitor) is None

    competing_fee = only_reference + [Row("INV-3", "C2", "ACME LTD", 51_000, date(2026, 1, 6), 0.9)]
    assert "unambiguous open exact or fee_window candidate" in escalation_problem(
        referenced, competing_fee
    )

    two_fee_payers = only_reference + [
        Row("INV-3", "C2", "ACME LTD", 51_000, date(2026, 1, 6), 0.9),
        Row("INV-4", "C3", "ACME LTD", 51_000, date(2026, 1, 7), 0.9),
    ]
    assert escalation_problem(referenced, two_fee_payers) is None
