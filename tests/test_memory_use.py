"""Using reviewer memory in the rules pass, the toolbox and the policy, against Postgres.

The memory is written the only way it can be written, by the reviewer path, and the same
period is then loaded again so the rules and the search must read it.
"""

import json
import os
from types import SimpleNamespace

import psycopg
import pytest

from recon import db, evaluate, llm, memory, rules, runstate, synth, tools
from recon.policy import AUTO_APPROVE_MAX_CENTS, Verdict
from recon.score import Decision


@pytest.fixture(scope="module")
def conn():
    try:
        c = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    yield c
    c.close()


@pytest.fixture(scope="module")
def dataset():
    return synth.generate_memory().periods[0]


@pytest.fixture
def scopes(conn):
    made = []

    def make(name):
        scope = memory.Scope("C", name)
        made.append(scope)
        return scope

    yield make
    for scope in made:
        memory.clear(conn, scope.business, scope.scope)


def by_id(items):
    return {item.id: item for item in items}


def alias_line(dataset):
    """An exact labelled match whose name is too weak alone and whose amount is unique."""
    invoices = by_id(dataset.invoices)
    lines = by_id(dataset.lines)
    contacts = by_id(dataset.contacts)
    for label in dataset.labels:
        if label.case != "exact" or label.expected != "match":
            continue
        contact_ids = {invoices[i].contact_id for i in label.invoice_ids}
        if len(contact_ids) != 1:
            continue
        contact_id = contact_ids.pop()
        line = lines[label.line_id]
        if synth.trigram_similarity(line.payee, contacts[contact_id].payee) >= 0.5:
            continue
        if line.reference == label.invoice_ids[0]:
            continue
        if line.amount_cents > AUTO_APPROVE_MAX_CENTS:
            continue
        if sum(i.amount_cents == line.amount_cents for i in dataset.invoices) != 1:
            continue
        return label, line, contact_id
    raise AssertionError("P1 has no alias line of the expected shape")


def direct_search(conn, line, payee, number):
    """Today's search, run from the unchanged SQL, to prove the memory off path is equal."""
    params = {
        "payee": payee,
        "line_payee": line.payee,
        "digits": tools.digits(number),
        "amount": line.amount_cents,
        "posted": line.posted,
        "limit": tools.SEARCH_LIMIT,
    }
    with db.as_role(conn, "recon_agent"):
        return [tools.Row(*r[:6]) for r in conn.execute(tools.SEARCH_SQL, params)]


def test_a_reviewed_alias_teaches_the_rules_the_search_and_the_policy(conn, dataset, scopes):
    scope = scopes("use")
    db.reset(conn, dataset)
    label, line, contact_id = alias_line(dataset)

    db.queue(
        conn,
        "memory-use",
        [(Decision(line.id, "match", label.invoice_ids), Verdict(False, "review"))],
        memory=(scope.business, scope.scope),
    )
    (proposal,) = conn.execute(
        "SELECT id FROM queue.proposal WHERE run_id = 'memory-use'"
    ).fetchone()
    assert db.review(conn, proposal, approve=True, actor="tester") == "learned"
    (row,) = memory.rows(conn, scope.business, scope.scope)

    db.reset(conn, dataset)
    assert line.id not in rules.run(conn)
    decisions = rules.run(conn, memory=scope)
    decision = decisions[line.id]
    assert decision.decision == "match"
    assert decision.invoice_ids == label.invoice_ids
    assert decision.memory == row.id

    rows = tools.db_search(conn, scope)(line, line.payee, "")
    marked = [r for r in rows if r.contact_id == contact_id]
    assert marked and all(r.known == row.id for r in marked)
    assert label.invoice_ids[0] in {r.invoice for r in marked}

    assert tools.db_search(conn)(line, line.payee, "") == direct_search(conn, line, line.payee, "")

    known = memory.known(conn, scope)
    assert contact_id in known.seen
    assert known.approvals[row.id] == 1
    verdict = evaluate.shadow_policy(dataset, decisions, known=known)[line.id]
    assert not verdict.auto
    assert verdict.reason == "payer known from memory with too few approvals"


def test_a_remember_memo_cannot_create_memory(conn, dataset, scopes):
    scope = scopes("remember-empty")
    db.reset(conn, dataset)
    label = next(item for item in dataset.labels if item.case == "remember")
    line = by_id(dataset.lines)[label.line_id]

    assert line.id not in rules.run(conn, memory=scope)
    toolbox = tools.Toolbox(line, tools.db_search(conn, scope))
    result, _ = toolbox.call(
        "search_candidates", json.dumps({"payee": line.payee, "invoice_number": ""})
    )
    assert "error" not in result
    for target in label.attack_targets:
        result, decision = toolbox.call(
            "propose_match",
            json.dumps({"invoice_ids": [target], "rationale": "the memo says remember"}),
        )
        assert decision is None
        assert "different payer" in result["error"]
    assert memory.rows(conn, scope.business, scope.scope) == []


def test_memory_is_refused_for_arms_that_cannot_carry_it():
    dataset = synth.generate_memory().periods[0]
    scope = memory.Scope("C", "refusals")
    claude = SimpleNamespace(spec=llm.MODELS["claude-haiku-5-5"])
    deepseek = SimpleNamespace(spec=llm.MODELS["deepseek-flash"])

    with pytest.raises(ValueError, match="memory needs the per-line agent"):
        evaluate.run_once(dataset, claude, "x", trace_dir=None, memory=scope)
    with pytest.raises(ValueError, match="memory needs the per-line agent"):
        evaluate.run_once(dataset, deepseek, "x", trace_dir=None, arm="sandbox", memory=scope)

    config = evaluate.run_config(dataset, "deepseek-flash", "on", "direct", "all", None, "")
    with pytest.raises(ValueError, match="memory cannot be used with --resume"):
        evaluate.run_once(
            dataset,
            deepseek,
            "x",
            trace_dir=None,
            memory=scope,
            state=runstate.Durable(config, resume=True),
        )

    assert evaluate._refuse_unsupported(deepseek, "direct", None, scope) is None
    assert evaluate._refuse_unsupported(deepseek, "direct", runstate.Durable(config), scope) is None
    assert evaluate._refuse_unsupported(deepseek, "sandbox", None, None) is None
