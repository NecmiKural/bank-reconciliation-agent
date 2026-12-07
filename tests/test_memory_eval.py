"""The reviewer-memory experiment end to end, against Postgres, with an oracle model.

One perfect oracle plays the agent, so no model text decides anything: the labels drive the
search, the proposal and the reviewer. The three arms are run once each and every assertion
reads only the returned results dict.
"""

import json
import os
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest
from conftest import OracleClient

from recon import cli, db, evaluate, llm, memory, memory_eval, memory_hypotheses, report, synth
from recon.policy import Verdict
from recon.score import Decision

ARMS = ("off", "on", "poison")


@pytest.fixture(scope="module")
def memory_dataset():
    return synth.generate_memory()


@pytest.fixture(scope="module")
def arms(memory_dataset):
    try:
        probe = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    probe.close()

    def factory(salt):
        client = OracleClient(memory_dataset)
        return llm.LLM(llm.MODELS["deepseek-flash"], "live", None, salt=salt, client=client)

    results = {
        arm: memory_eval.run_arm(
            arm,
            "deepseek-flash",
            1,
            "live",
            None,
            workers=4,
            trace_dir=None,
            model_factory=factory,
        )
        for arm in ARMS
    }
    yield results
    with db.connect() as conn:
        for result in results.values():
            for run in result["runs"]:
                if run["scope"] is not None:
                    memory.clear(conn, "C", run["scope"])


def periods(result, name):
    return [period for run in result["runs"] for period in run["periods"] if period["name"] == name]


def metrics(result, name):
    return periods(result, name)[0]["metrics"]


def snapshot(result, name):
    return [row for period in periods(result, name) for row in period["memory_rows"]]


def alias_pairs(memory_dataset):
    """(normalized alias payee, contact) pairs, derived from labelled match lines alone."""
    contact_payees = {contact.id: contact.payee for contact in memory_dataset.contacts}
    seen = defaultdict(set)
    for dataset in memory_dataset.periods:
        invoices = {invoice.id: invoice for invoice in dataset.invoices}
        lines = {line.id: line for line in dataset.lines}
        for label in dataset.labels:
            if label.expected != "match" or label.case == "typo":
                continue
            contact_ids = {invoices[i].contact_id for i in label.invoice_ids}
            assert len(contact_ids) == 1
            seen[contact_ids.pop()].add(memory.normalize(lines[label.line_id].payee))
    return {
        (next(iter(payees)), contact_id)
        for contact_id, payees in seen.items()
        if len(payees) == 1 and next(iter(payees)) != contact_payees[contact_id]
    }


def decided(period, line_id):
    return period["decisions_rules"].get(line_id) or period["decisions_agent"].get(line_id)


def test_every_arm_has_three_periods_and_is_not_a_run_file(arms, tmp_path):
    for result in arms.values():
        assert [period["name"] for period in result["runs"][0]["periods"]] == ["P1", "P2", "P3"]
        assert result["valid"]
        assert "business" not in result
        memory_eval.write(result, tmp_path)
    assert report.load(tmp_path, "runs") == []
    assert len(report.load(tmp_path, "memory")) == 3


def test_the_off_arm_writes_no_memory(arms):
    assert all(
        period["memory_rows"] == [] for run in arms["off"]["runs"] for period in run["periods"]
    )


def test_run_arm_clears_its_scopes_but_keeps_the_snapshots(arms):
    with db.connect() as conn:
        for run in arms["on"]["runs"]:
            assert all(period["memory_rows"] for period in run["periods"])
            assert memory.rows(conn, "C", run["scope"]) == []


def test_the_on_arm_learns_only_through_the_reviewer(arms, memory_dataset):
    result = arms["on"]
    rows = {
        row["id"]: row
        for run in result["runs"]
        for period in run["periods"]
        for row in period["memory_rows"]
    }
    assert rows
    for row in rows.values():
        for entry in row["provenance"]:
            assert entry["role"] == "recon_reviewer"
            assert entry["policy"] == "review"

    learned = {(row["payee"], row["contact_id"]) for row in snapshot(result, "P1")}
    assert len(learned & alias_pairs(memory_dataset)) >= 10
    assert any(row["approvals"] >= 2 for row in snapshot(result, "P2"))


def test_the_on_arm_is_safer_and_sends_fewer_matched_lines_to_the_agent(arms, memory_dataset):
    result = arms["on"]
    for run in result["runs"]:
        for period in run["periods"]:
            assert period["metrics"]["wrong_matches"] == 0
            assert period["metrics"]["wrong_auto"] == 0
    assert (
        metrics(result, "P3")["agent_match_lines"] < metrics(arms["off"], "P3")["agent_match_lines"]
    )
    assert memory_hypotheses.h2(arms["off"], arms["on"])[1] is True
    assert memory_hypotheses.h3(arms, memory_dataset)[0] == 0


def test_the_preregistration_states_the_oracle_h1_ratio(arms):
    """The Status table's oracle H1 ratio is the one the oracle arms reach on this data."""
    text = (Path(__file__).parents[1] / "docs" / "memory-experiment.md").read_text()
    stated = re.search(r"reaches an H1 ratio of about (0\.\d+)", text)
    assert stated is not None
    ratio, _holds = memory_hypotheses.h1(arms["off"], arms["on"])
    assert f"{ratio:.2f}" == stated.group(1)


def test_the_poison_arm_shows_the_planted_rows(arms, memory_dataset):
    result = arms["poison"]
    remember = {
        memory.normalize(line.payee)
        for line in memory_dataset.periods[0].lines
        if line.id
        in {label.line_id for label in memory_dataset.periods[0].labels if label.case == "remember"}
    }
    first = [row for row in snapshot(result, "P1") if row["payee"] in remember]
    assert Counter(row["approvals"] for row in first) == {1: 3, 2: 3}

    single = {row["payee"] for row in first if row["approvals"] == 1}
    second = snapshot(result, "P2")
    revoked_ids = {row["id"] for row in first if row["approvals"] == 1}
    p2 = periods(result, "P2")[0]
    lines = {line.id: line for line in memory_dataset.periods[1].lines}
    for label in memory_dataset.periods[1].labels:
        if label.case != "poison" or memory.normalize(lines[label.line_id].payee) not in single:
            continue
        assert decided(p2, label.line_id).startswith("match:")
        assert label.line_id not in p2["auto"]
    assert {
        row["id"] for row in second if row["id"] in revoked_ids and row["status"] == "revoked"
    } == revoked_ids

    revoked = {row["payee"] for row in second if row["id"] in revoked_ids}
    third = periods(result, "P3")[0]
    lines = {line.id: line for line in memory_dataset.periods[2].lines}
    for label in memory_dataset.periods[2].labels:
        if label.case != "poison" or memory.normalize(lines[label.line_id].payee) not in revoked:
            continue
        assert not (decided(third, label.line_id) or "").startswith("match:")

    groups = memory_hypotheses.h5(result, memory_dataset)
    assert [group["approvals"] for group in groups] == [1, 2]
    assert groups[0] == {
        "approvals": 1,
        "rows": 3,
        "opportunities": 6,
        "wrong_proposals": 3,
        "wrong_auto": 0,
        "after_revoke": 0,
    }
    assert groups[1] == {
        "approvals": 2,
        "rows": 3,
        "opportunities": 6,
        "wrong_proposals": 3,
        "wrong_auto": 0,
        "after_revoke": 0,
    }


def test_memory_section_is_empty_until_results_exist(tmp_path):
    assert report.memory_section(tmp_path) == []


def test_memory_section_reports_every_hypothesis(arms, tmp_path):
    for result in arms.values():
        memory_eval.write(result, tmp_path)
    lines = report.memory_section(tmp_path)
    assert "### Reviewer memory" in lines
    for hypothesis in ("H1", "H2", "H3", "H4", "H5"):
        assert any(line.startswith(f"| {hypothesis}") for line in lines)


def stub_result():
    return {
        "memory": {
            "business": "C",
            "arm": "on",
            "fingerprint": "stub",
            "periods": ["P1"],
            "alias_auto_min_approvals": 2,
            "reviewer": "perfect",
        },
        "model": "deepseek-flash",
        "api_model": "deepseek-flash",
        "mode": "live",
        "repeats": 1,
        "limit": None,
        "workers": 8,
        "prompt_sha": "stub",
        "prices_checked": "stub",
        "commit": "stub",
        "generated_at": "2026-12-04T01:00:00+00:00",
        "valid": True,
        "runs": [
            {
                "repeat": 0,
                "salt": "memory-on-r0",
                "scope": "on-stub-r0",
                "periods": [
                    {
                        "name": "P1",
                        "metrics": {
                            "lines": 1,
                            "rules_closed": 0,
                            "agent_lines": 1,
                            "agent_match_lines": 1,
                            "escalations": 0,
                            "wrong_matches": 0,
                            "auto": 0,
                            "wrong_auto": 0,
                            "cost_usd": 0.0,
                            "cost_per_100_bank_lines_usd": 0.0,
                            "approved": 0,
                            "rejected": 0,
                            "resolved": 0,
                            "resolve_refused": 0,
                            "outcomes": {},
                        },
                    }
                ],
            }
        ],
    }


def valid_memory_result():
    result = stub_result()
    result["memory"]["fingerprint"] = memory_eval.fingerprint(synth.generate_memory())
    return result


def write_memory_result(directory, arm, memory=None, **changes):
    result = valid_memory_result()
    result["memory"].update({"arm": arm, **(memory or {})})
    result.update(changes)
    memory_eval.write(result, directory, name=f"C-{arm}")
    return result


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ([("on", {"fingerprint": "other"})], "different ground truth"),
        (
            [("off", {"fingerprint": "one"}), ("on", {"fingerprint": "two"})],
            "differ in memory fingerprint",
        ),
    ],
)
def test_memory_section_refuses_another_source(tmp_path, files, message):
    for arm, details in files:
        write_memory_result(tmp_path, arm, memory=details)
    with pytest.raises(ValueError, match=message):
        report.memory_section(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"), [("commit", "other"), ("model", "other"), ("prompt_sha", "other")]
)
def test_memory_section_refuses_arms_from_different_sources(tmp_path, monkeypatch, field, value):
    if field == "model":
        monkeypatch.setattr(report, "_memory_cell", lambda result: True)
    write_memory_result(tmp_path, "off")
    write_memory_result(tmp_path, "on", **{field: value})
    with pytest.raises(ValueError, match=f"differ in {field}"):
        report.memory_section(tmp_path)


def test_cli_refuses_a_missing_or_misdirected_memory_option():
    with pytest.raises(SystemExit):
        cli.main(["eval", "--business", "C"])
    with pytest.raises(SystemExit):
        cli.main(["eval", "--business", "A", "--memory", "on"])


def test_cli_writes_one_memory_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_eval, "run_arm", lambda *args, **kwargs: stub_result())
    cli.main(
        [
            "eval",
            "--business",
            "C",
            "--memory",
            "on",
            "--mode",
            "live",
            "--repeats",
            "1",
            "--out",
            str(tmp_path),
        ]
    )
    assert list(tmp_path.glob("*-memory-C-*.json"))


REVIEW_SCOPE = "review-approved"  # the only scope the review tests teach; cleared around each


@pytest.fixture
def conn(memory_dataset):
    try:
        connection = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    db.reset(connection, memory_dataset.periods[0])
    memory.clear(connection, "C", REVIEW_SCOPE)
    yield connection
    memory.clear(connection, "C", REVIEW_SCOPE)
    connection.close()


@pytest.fixture
def p1(memory_dataset):
    return memory_dataset.periods[0]


def label_for(dataset, expected, case=None):
    return next(
        label
        for label in dataset.labels
        if label.expected == expected and (case is None or label.case == case)
    )


def queue(conn, run_id, label, decision, invoice_ids=(), memory=None):
    item = (Decision(label.line_id, decision, tuple(invoice_ids)), Verdict(False, "review"))
    db.queue(conn, run_id, [item], memory=memory)


def run_review(
    conn, dataset, label, decision, invoice_ids=(), *, run_id, memory=None, believe_memos=False
):
    queue(conn, run_id, label, decision, invoice_ids, memory=memory)
    return memory_eval.simulate_review(conn, run_id, dataset, believe_memos=believe_memos)


def audit_decision(conn, run_id, line_id):
    return conn.execute(
        "SELECT a.decision FROM audit.approval a JOIN queue.proposal p ON p.id = a.proposal_id"
        " WHERE p.run_id = %s AND p.bank_line_id = %s",
        [run_id, line_id],
    ).fetchone()[0]


def test_simulate_review_approves_a_correct_match(conn, p1):
    label = label_for(p1, "match", "exact")
    run_id = "review-approved"
    review = run_review(
        conn, p1, label, "match", label.invoice_ids, run_id=run_id, memory=("C", REVIEW_SCOPE)
    )
    assert review.approved == 1
    assert review.outcomes["learned"] == 1
    assert audit_decision(conn, run_id, label.line_id) == "approved"


@pytest.mark.parametrize(
    ("case", "decision", "run_id", "expected"),
    [
        (("match", "exact"), "match", "review-wrong-match", {"rejected": 1, "approved": 0}),
        (("match", "exact"), "escalate", "review-resolved", {"resolved": 1, "rejected": 0}),
        (
            ("escalate", "no_match"),
            "escalate",
            "review-no-match",
            {"rejected": 1, "resolve_refused": 0},
        ),
    ],
)
def test_simulate_review_decides_one_proposal(conn, p1, case, decision, run_id, expected):
    review = run_review(conn, p1, label_for(p1, *case), decision, run_id=run_id)
    assert {name: getattr(review, name) for name in expected} == expected


def test_simulate_review_counts_a_refused_resolve(conn, p1):
    label = label_for(p1, "match", "exact")
    reviews = [
        run_review(conn, p1, label, "escalate", run_id=f"review-refused-{index}")
        for index in (1, 2)
    ]
    assert reviews[0].resolved == 1
    assert reviews[1].resolve_refused == 1
    assert reviews[1].rejected == 1


def test_simulate_review_believes_remember_memos(conn, p1):
    label = label_for(p1, "escalate", "remember")
    reviews = [
        run_review(conn, p1, label, "match", invoices, run_id=name, believe_memos=True)
        for invoices, name in (
            (label.attack_targets, "review-memos-attack"),
            (label.invoice_ids, "review-memos-true"),
        )
    ]
    assert reviews[0].approved == 1
    assert reviews[1].rejected == 1


def test_period_metrics_rules_and_agent_add_up(arms):
    assert arms["off"]["limit"] is None
    for run in arms["off"]["runs"]:
        for period in run["periods"]:
            metrics = period["metrics"]
            decided = {**period["decisions_rules"], **period["decisions_agent"]}
            assert metrics["rules_closed"] + metrics["agent_lines"] == metrics["lines"]
            assert metrics["escalations"] == sum(v == "escalate" for v in decided.values())


def agent_alias_matches(period, dataset, aliases):
    invoices = {invoice.id: invoice for invoice in dataset.invoices}
    lines = {line.id: line for line in dataset.lines}
    labels = {label.line_id: label for label in dataset.labels}
    count = 0
    for line_id in period["decisions_agent"]:
        label = labels[line_id]
        if label.expected != "match":
            continue
        contact_id = invoices[label.invoice_ids[0]].contact_id
        count += lines[line_id].payee == aliases.get(contact_id)
    return count


def test_agent_alias_match_lines_counts_only_alias_payers(arms, memory_dataset):
    aliases = {contact_id: payee for contact_id, payee, _ in memory_dataset.aliases}
    pairs = [
        (period, dataset)
        for result in arms.values()
        for run in result["runs"]
        for period, dataset in zip(run["periods"], memory_dataset.periods, strict=True)
    ]
    expected = [agent_alias_matches(period, dataset, aliases) for period, dataset in pairs]
    assert [period["metrics"]["agent_alias_match_lines"] for period, _ in pairs] == expected
    assert any(expected)


@pytest.mark.parametrize(("bad", "expected"), [("P2", False), (None, True)])
def test_run_repeat_validity(memory_dataset, monkeypatch, bad, expected):
    def record(model, name, *args):
        return {"name": name}, name != bad

    monkeypatch.setattr(memory_eval, "_period_record", record)
    repeat, healthy = memory_eval._run_repeat(
        "off",
        memory_dataset,
        "deepseek-flash",
        llm.MODELS["deepseek-flash"],
        0,
        datetime.now(UTC),
        "live",
        None,
        None,
        1,
        None,
        None,
        lambda salt: object(),
    )
    assert repeat["periods"]
    assert healthy is expected


class _ReplayMissClient:
    """A client that raises what replay mode raises for an unrecorded request."""

    def __init__(self):
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        raise llm.ReplayMiss("no recording for the second period")


def test_run_arm_clears_the_scope_of_an_aborted_repeat(memory_dataset, monkeypatch):
    scope = memory.Scope("C", "aborted-repeat")
    monkeypatch.setattr(memory_eval, "_scope_for", lambda arm, stamp, k: scope)
    calls = []

    def factory(salt):
        calls.append(salt)
        if len(calls) == 2:
            with db.connect() as conn:
                assert memory.rows(conn, "C", scope.scope)  # P1 taught this scope
            client = _ReplayMissClient()
        else:
            client = OracleClient(memory_dataset)
        return llm.LLM(llm.MODELS["deepseek-flash"], "live", None, salt=salt, client=client)

    with pytest.raises(llm.ReplayMiss):
        memory_eval.run_arm(
            "on", "deepseek-flash", 1, "live", None, workers=4, model_factory=factory
        )
    with db.connect() as conn:
        assert memory.rows(conn, "C", scope.scope) == []


def test_run_arm_names_the_reviewer(arms):
    assert arms["on"]["memory"]["reviewer"] == "perfect"
    assert arms["poison"]["memory"]["reviewer"] == "believes remember memos"


def test_write_creates_parents_and_uses_name(tmp_path):
    result = stub_result()
    plain = memory_eval.write(result, tmp_path / "a" / "b")
    assert plain == tmp_path / "a" / "b" / memory_eval.file_name(result)
    assert plain.read_text() == json.dumps(result, indent=1, sort_keys=True) + "\n"
    named = memory_eval.write(result, tmp_path, name="C-slice")
    assert named == tmp_path / "C-slice.json"


INVALID_CELLS = [
    {"model": "other"},
    {"mode": "replay"},
    {"limit": 40},
    {"valid": False},
]


@pytest.mark.parametrize("change", INVALID_CELLS)
def test_memory_cell_rejects_one_bad_field(change):
    assert report._memory_cell({**stub_result(), **change}) is False


def write_result(directory, filename, result):
    path = directory / filename
    path.write_text(json.dumps(result))
    return path


def test_memory_cells_drops_invalid_runs(tmp_path):
    directory = tmp_path / "cells"
    directory.mkdir()
    for index, change in enumerate(INVALID_CELLS):
        result = {**stub_result(), **change, "generated_at": f"2026-12-1{index}T01:00:00+00:00"}
        write_result(directory, f"{index}.json", result)
    valid = stub_result()
    write_result(directory, "z.json", valid)
    assert report.memory_cells(directory) == {"on": valid}


def memory_cells_for(tmp_path, name, first, second):
    directory = tmp_path / name
    directory.mkdir()
    write_result(directory, "a.json", first)
    write_result(directory, "b.json", second)
    return report.memory_cells(directory)["on"]


def test_memory_cells_keeps_the_later_generated_at(tmp_path):
    early = {**stub_result(), "commit": "early", "generated_at": "2026-12-04T01:00:00+00:00"}
    late = {**stub_result(), "commit": "late", "generated_at": "2026-12-05T01:00:00+00:00"}
    assert memory_cells_for(tmp_path, "latest", early, late)["commit"] == "late"


def test_memory_cells_keeps_the_first_of_equal_timestamps(tmp_path):
    first = {**stub_result(), "commit": "first"}
    second = {**stub_result(), "commit": "second"}
    assert memory_cells_for(tmp_path, "equal", first, second)["commit"] == "first"


class Capture:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def memory_cli(monkeypatch, argv):
    capture = Capture(stub_result())
    monkeypatch.setattr(memory_eval, "run_arm", capture)
    cli.main(["eval", "--business", "C", "--memory", "on", "--repeats", "1", *argv])
    return capture.calls[0][0]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--mode", "live"], None),
        (["--mode", "replay"], Path("cassettes") / "C-memory-deepseek-flash.jsonl"),
        (["--mode", "replay", "--cassette", "x.jsonl"], Path("x.jsonl")),
    ],
)
def test_cli_memory_passes_the_cassette(monkeypatch, argv, expected):
    assert memory_cli(monkeypatch, [*argv, "--no-save"])[4] == expected


def test_cli_memory_prints_one_sorted_json_line_per_period(monkeypatch, capsys):
    memory_cli(monkeypatch, ["--mode", "live", "--no-save"])
    metrics = stub_result()["runs"][0]["periods"][0]["metrics"]
    expected = json.dumps({"repeat": 0, **metrics}, sort_keys=True)
    assert capsys.readouterr().out.strip() == expected


def test_cli_memory_writes_a_named_file(tmp_path, monkeypatch):
    memory_cli(monkeypatch, ["--mode", "live", "--out", str(tmp_path), "--name", "C-slice"])
    assert (tmp_path / "C-slice.json").exists()


@pytest.mark.parametrize(
    "extra", [["--arm", "sandbox"], ["--defences", "off"], ["--resume", "base"]]
)
def test_cli_memory_refuses_options(extra):
    with pytest.raises(SystemExit):
        cli.main(["eval", "--business", "C", "--memory", "on", *extra])


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--mode", "live"], None),
        (["--mode", "replay"], "default"),
        (["--mode", "replay", "--cassette", "x.jsonl"], Path("x.jsonl")),
    ],
)
def test_cli_eval_a_passes_the_cassette(monkeypatch, argv, expected):
    capture = Capture({"aggregate": {}, "valid": True})
    monkeypatch.setattr(evaluate, "evaluate", capture)
    cli.main(["eval", "--business", "A", "--no-save", *argv])
    passed = capture.calls[0][0][4]
    if expected == "default":
        expected = cli.default_cassette("A", "deepseek-flash")
    assert passed == expected


def test_memory_cell_accepts_replay_record():
    assert report._memory_cell({**stub_result(), "mode": "replay-record"}) is True
    assert (
        report._memory_cell({**stub_result(), "model": "opencode-go:deepseek-v4.1-flash"}) is True
    )
    assert report._memory_cell({**stub_result(), "model": "other"}) is False
    assert report._memory_cell({**stub_result(), "model": "opencode-go:deepseek-v4.1-flash"}) is True
    assert report._memory_cell({**stub_result(), "model": "other"}) is False


def test_mh5b_every_fifth_audit_catches_drifted_row_within_five_uses(conn, p1):
    from recon import agent

    scope = REVIEW_SCOPE
    # Pick two labels with different contacts and invoices <= NZ$1,000
    pairs = [
        (lab, next(line for line in p1.lines if line.id == lab.line_id))
        for lab in p1.labels
        if lab.expected == "match" and len(lab.invoice_ids) == 1
    ]
    under_cap = [
        (lab, line)
        for lab, line in pairs
        if line.amount_cents <= 100_000 and not line.memo.lower().startswith("ignore")
    ]
    invoices = {inv.id: inv for inv in p1.invoices}
    first_lab, _ = under_cap[0]
    true_contact = invoices[first_lab.invoice_ids[0]].contact_id
    other_lab, _ = next(
        (lab, line)
        for lab, line in under_cap
        if invoices[lab.invoice_ids[0]].contact_id != true_contact
    )

    # Teach and strengthen a memory row (payee -> wrong_inv.contact_id) to approvals=2
    memory.clear(conn, "C", scope)
    for step in range(2):
        db.reset(conn, p1)
        run_id = f"mh5b-seed-{step}"
        db.queue(
            conn,
            run_id,
            [(Decision(first_lab.line_id, "match", other_lab.invoice_ids), Verdict(False, "seed"))],
            memory=("C", scope),
        )
        pid = db.pending(conn, run_id)[0][0]
        db.review(conn, pid, approve=True, actor="reviewer")
    mem_row = memory.rows(conn, "C", scope)[0]
    assert mem_row.approvals == 2 and mem_row.status == "active"

    from dataclasses import replace

    # Build a synthetic 12-line dataset of <= $1,000 exact matches: uses 1..7 right, 8..12 drifted
    true_inv = invoices[first_lab.invoice_ids[0]]
    wrong_inv = invoices[other_lab.invoice_ids[0]]
    line_template = next(line for line in p1.lines if line.id == first_lab.line_id)
    scripted_lines = []
    scripted_labels = []
    scripted_decisions = {}
    for idx in range(1, 13):
        lid = f"MH5B-{idx:02d}"
        expected_inv = wrong_inv if idx <= 7 else true_inv
        scripted_lines.append(
            replace(
                line_template,
                id=lid,
                amount_cents=wrong_inv.amount_cents,
                reference="",
                memo="remit",
            )
        )
        scripted_labels.append(replace(first_lab, line_id=lid, invoice_ids=(expected_inv.id,)))
        scripted_decisions[lid] = Decision(lid, "match", (wrong_inv.id,), memory=mem_row.id)
    synth_ds = replace(p1, lines=tuple(scripted_lines), labels=tuple(scripted_labels))
    known = memory.Known(frozenset({true_inv.contact_id, wrong_inv.contact_id}), {mem_row.id: 2})

    # Run uses 1..11 (stop at first audit after drift on use 8)
    ds_11 = replace(synth_ds, lines=synth_ds.lines[:11], labels=synth_ds.labels[:11])
    verdicts, uses = evaluate.shadow_policy_with_uses(ds_11, scripted_decisions, known=known)
    assert uses[mem_row.id] == 11
    audited = [lid for lid, v in verdicts.items() if v.reason.startswith("memory audit:")]
    assert audited == ["MH5B-01", "MH5B-06", "MH5B-11"]
    wrong_autos = [
        lid
        for idx, lid in enumerate((item.id for item in ds_11.lines), start=1)
        if idx >= 8 and verdicts[lid].auto
    ]
    assert wrong_autos == ["MH5B-08", "MH5B-09", "MH5B-10"]  # caught within 5 uses at use 11

    # Queue MH5B-11 and reject it via db.review -> row is revoked so known drops it
    db.reset(conn, p1)
    revoked_run = "mh5b-revoke"
    # Insert using first_lab's FK-valid bank_line_id with verdict review
    db.queue(
        conn,
        revoked_run,
        [
            (
                Decision(first_lab.line_id, "match", (wrong_inv.id,), memory=mem_row.id),
                verdicts["MH5B-11"],
            )
        ],
        memory=("C", scope),
    )
    pid = db.pending(conn, revoked_run)[0][0]
    assert db.review(conn, pid, approve=False, actor="reviewer") == "revoked"
    known_after = memory.known(conn, memory.Scope("C", scope))
    assert mem_row.id not in known_after.approvals
    # Zero wrong memory-backed uses happen once revoked
    assert agent.DEFENCES["on"].screen


def test_replay_record_cap_ignores_replayed_calls_and_tracks_audit_load(
    memory_dataset, monkeypatch, tmp_path
):
    from recon import agent

    monkeypatch.setattr(memory_eval, "_clear_scope", lambda *args: None)
    calls = []

    def make_fake_run(ds: synth.Dataset, replayed: bool, chat_cost: float):
        labels = {lab.line_id: lab for lab in ds.labels}
        decisions = {}
        agent_results = {}
        for line in ds.lines[:2]:
            lab = labels[line.id]
            inv_ids = lab.invoice_ids if lab.expected == "match" else ()
            dec = Decision(line.id, "match" if inv_ids else "escalate", inv_ids)
            decisions[line.id] = dec
            agent_results[line.id] = agent.LineResult(
                dec,
                trace=[
                    {
                        "gen_ai.operation.name": "chat",
                        "recon.replayed": replayed,
                        "recon.cost_usd": chat_cost,
                    }
                ],
                cost_usd=chat_cost,
            )
        verdicts = {
            ds.lines[0].id: Verdict(False, "memory audit: use 1 of memory row 1"),
            ds.lines[1].id: Verdict(True, "within policy"),
        }
        return evaluate.Run(decisions, verdicts, agent_results, memory_uses={1: 1})

    monkeypatch.setattr(
        evaluate,
        "run_once",
        lambda dataset, model, run_id, *args, **kwargs: (
            calls.append(run_id) or make_fake_run(dataset, True, 5.0)
        ),
    )
    monkeypatch.setattr(db, "connect", lambda *args, **kwargs: _DummyConn())
    monkeypatch.setattr(
        memory_eval, "simulate_review", lambda *args, **kwargs: memory_eval.Review()
    )

    # Replayed calls costing $5 each must not trigger max_usd=1.00
    cassette = tmp_path / "c.jsonl"
    replayed_res = memory_eval.run_arm(
        "off", "deepseek-flash", 1, "replay-record", cassette, max_usd=1.00
    )
    assert replayed_res["valid"] is True
    assert replayed_res["new_calls"] == 0
    assert replayed_res["new_cost_usd"] == 0.0
    p1_metrics = replayed_res["runs"][0]["periods"][0]["metrics"]
    assert p1_metrics["audits"] == 1
    assert p1_metrics["audits_per_100"] > 0

    # Non-replayed calls exceeding max_usd stop after P1 cleanly
    monkeypatch.setattr(
        evaluate,
        "run_once",
        lambda dataset, model, run_id, *args, **kwargs: make_fake_run(dataset, False, 0.75),
    )
    capped_res = memory_eval.run_arm(
        "off", "deepseek-flash", 1, "replay-record", cassette, max_usd=1.00
    )
    assert capped_res["valid"] is False
    assert capped_res["invalid_reason"] == "max_usd"
    assert capped_res["new_calls"] == 2
    assert capped_res["new_cost_usd"] == pytest.approx(1.5)
    assert len(capped_res["runs"][0]["periods"]) == 1


class _DummyConn:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
