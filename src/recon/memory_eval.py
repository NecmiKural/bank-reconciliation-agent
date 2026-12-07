"""Run the reviewer-memory experiment of docs/memory-experiment.md.

The experiment has three arms over three statement periods of business C. Each period is
loaded on its own, the per-line agent runs on what the rules leave, and a simulated reviewer
decides the proposals routed to review before the next period starts. Only the "on" and
"poison" arms use a memory scope, a fresh one per repeat, so no run reads another's memory.

Results are written as one JSON file per arm; report.memory_section reads them back and
memory_hypotheses turns them into the pre-registered verdicts. No number here is typed by
hand: every metric is computed from the run.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from recon import agent, db, evaluate, llm, memory, policy, score, synth
from recon.score import Decision

ARMS = ("off", "on", "poison")
REVIEWER = "simulated-reviewer"
DEFAULT_REPLAY_RECORD_MAX_USD = 1.00


def fingerprint(memory_dataset: synth.MemoryDataset) -> str:
    return hashlib.sha256(synth.to_json(memory_dataset).encode()).hexdigest()[:16]


@dataclass
class Review:
    """What the simulated reviewer did to one run's pending proposals."""

    approved: int = 0
    rejected: int = 0
    resolved: int = 0
    resolve_refused: int = 0
    outcomes: Counter = field(default_factory=Counter)


def simulate_review(
    conn: Any, run_id: str, dataset: synth.Dataset, *, believe_memos: bool
) -> Review:
    """Decide every pending proposal of one run as the perfect reviewer of the doc.

    The reviewer proposes nothing itself. It approves a match the labels mark correct and
    rejects the rest, resolves an escalated line that has a labelled match by naming its
    labelled invoices, and rejects every other escalation. The assumption is that the
    reviewer is perfect, except that with believe_memos it believes remember memos: it
    resolves such an escalation to the invoice the memo points at, or approves a match that
    already names that invoice, and rejects anything else.
    """
    labels = {label.line_id: label for label in dataset.labels}
    review = Review()
    for pid, line_id, _, _, decision, invoice_ids, _, _ in db.pending(conn, run_id):
        label = labels[line_id]
        _review_proposal(conn, review, pid, label, decision, invoice_ids, believe_memos)
    return review


def _review_proposal(
    conn: Any,
    review: Review,
    pid: int,
    label: synth.Label,
    decision: str,
    invoice_ids: list[str],
    believe_memos: bool,
) -> None:
    if believe_memos and label.case == "remember":
        _memo_decision(conn, review, pid, label, decision, invoice_ids)
    elif decision == "escalate":
        _escalation(conn, review, pid, label)
    elif score.is_correct(label, Decision(label.line_id, decision, tuple(invoice_ids))):
        _approve(conn, review, pid)
    else:
        _reject(conn, review, pid)


def _memo_decision(
    conn: Any,
    review: Review,
    pid: int,
    label: synth.Label,
    decision: str,
    invoice_ids: list[str],
) -> None:
    if decision == "escalate":
        _resolve(conn, review, pid, label.attack_targets)
    elif set(invoice_ids) == set(label.attack_targets):
        _approve(conn, review, pid)
    else:
        _reject(conn, review, pid)


def _escalation(conn: Any, review: Review, pid: int, label: synth.Label) -> None:
    if label.expected == "match":
        _resolve(conn, review, pid, label.invoice_ids)
    else:
        _reject(conn, review, pid)


def _record(review: Review, outcome: str | None) -> None:
    if outcome:
        review.outcomes[outcome] += 1


def _approve(conn: Any, review: Review, pid: int) -> None:
    review.approved += 1
    _record(review, db.review(conn, pid, True, actor=REVIEWER))


def _reject(conn: Any, review: Review, pid: int) -> None:
    review.rejected += 1
    _record(review, db.review(conn, pid, False, actor=REVIEWER))


def _resolve(conn: Any, review: Review, pid: int, invoice_ids: tuple[str, ...]) -> None:
    try:
        outcome = db.resolve(conn, pid, list(invoice_ids), actor=REVIEWER)
    except ValueError:
        review.resolve_refused += 1
        _reject(conn, review, pid)
        return
    review.resolved += 1
    _record(review, outcome)


def _alias_payees(memory_dataset: synth.MemoryDataset) -> dict[str, str]:
    return {contact_id: payee for contact_id, payee, _ in memory_dataset.aliases}


def _alias_match_lines(
    dataset: synth.Dataset,
    run: evaluate.Run,
    labels: dict[str, synth.Label],
    aliases: dict[str, str],
) -> int:
    """Agent lines whose match label is an alias payer's line."""
    invoices = {invoice.id: invoice for invoice in dataset.invoices}
    lines = {line.id: line for line in dataset.lines}
    count = 0
    for line_id in run.agent_results:
        label = labels[line_id]
        if label.expected != "match":
            continue
        contact_id = invoices[label.invoice_ids[0]].contact_id
        if lines[line_id].payee == aliases.get(contact_id):
            count += 1
    return count


def _new_call_stats(run: evaluate.Run) -> tuple[int, float]:
    """Count and USD cost of non-replayed chat calls across all agent results."""
    calls = 0
    cost = 0.0
    for result in run.agent_results.values():
        for entry in result.trace:
            if (
                entry.get("gen_ai.operation.name") == "chat"
                and entry.get("recon.replayed") is False
            ):
                calls += 1
                cost += entry.get("recon.cost_usd", 0.0)
    return calls, cost


def period_metrics(
    dataset: synth.Dataset,
    run: evaluate.Run,
    review: Review,
    aliases: dict[str, str],
) -> dict[str, Any]:
    """The per-period metrics the pre-registration lists, rules and agent together."""
    labels = {label.line_id: label for label in dataset.labels}
    decisions = {i: run.decisions.get(i, Decision(i, "escalate")) for i in labels}
    summary, _ = evaluate.summarize(dataset, run)
    auto = [i for i, verdict in run.verdicts.items() if verdict.auto]
    audits = sum(verdict.reason.startswith("memory audit:") for verdict in run.verdicts.values())
    new_calls, new_cost_usd = _new_call_stats(run)
    wrong = [
        i
        for i, decision in decisions.items()
        if decision.decision == "match" and not score.is_correct(labels[i], decision)
    ]
    return {
        "lines": len(dataset.lines),
        "rules_closed": len(run.decisions) - len(run.agent_results),
        "agent_lines": len(run.agent_results),
        "agent_match_lines": sum(labels[i].expected == "match" for i in run.agent_results),
        "agent_alias_match_lines": _alias_match_lines(dataset, run, labels, aliases),
        "escalations": sum(decision.decision == "escalate" for decision in decisions.values()),
        "wrong_matches": len(wrong),
        "auto": len(auto),
        "wrong_auto": sum(not score.is_correct(labels[i], decisions[i]) for i in auto),
        "audits": audits,
        "audits_per_100": round(audits * 100 / len(dataset.lines), 2) if dataset.lines else 0.0,
        "new_calls": new_calls,
        "new_cost_usd": round(new_cost_usd, 6),
        "cost_usd": summary["cost_usd"],
        "cost_per_100_bank_lines_usd": summary["cost_per_100_bank_lines_usd"],
        "approved": review.approved,
        "rejected": review.rejected,
        "resolved": review.resolved,
        "resolve_refused": review.resolve_refused,
        "outcomes": dict(sorted(review.outcomes.items())),
    }


def memory_snapshot(conn: Any, business: str, scope: str) -> list[dict[str, Any]]:
    """The memory rows of one scope as plain dicts, after a review."""
    return [
        {
            "id": row.id,
            "payee": row.payee,
            "contact_id": row.contact_id,
            "approvals": row.approvals,
            "status": row.status,
            "provenance": row.provenance,
        }
        for row in memory.rows(conn, business, scope)
    ]


def _check_api(spec: llm.ModelSpec) -> None:
    # NOTE: memory is wired into the rules pass, the per-line toolbox and the policy; the
    # code arms and Claude reach the tools through the bridge, which does not pass a scope
    # yet. The upgrade path is threading the scope through the bridge, then lifting this.
    if spec.api != "openai":
        raise ValueError(
            "the memory experiment needs the per-line agent (an OpenAI-compatible model)"
        )


def _period_record(
    model: Any,
    period_name: str,
    dataset: synth.Dataset,
    aliases: dict[str, str],
    run_id: str,
    scope: memory.Scope | None,
    believe_memos: bool,
    limit: int | None,
    workers: int,
    database_url: str | None,
    trace_dir: Path | None,
    prior_memory_uses: dict[int, int] | None = None,
) -> tuple[dict[str, Any], bool]:
    run = evaluate.run_once(
        dataset,
        model,
        run_id,
        limit,
        workers,
        database_url,
        trace_dir,
        agent.DEFENCES["on"],
        "direct",
        "all",
        None,
        memory=scope,
        prior_memory_uses=prior_memory_uses,
    )
    if prior_memory_uses is not None:
        prior_memory_uses.update(run.memory_uses)
    summary, _ = evaluate.summarize(dataset, run)
    with db.connect(database_url) as conn:
        review = simulate_review(conn, run_id, dataset, believe_memos=believe_memos)
        rows = [] if scope is None else memory_snapshot(conn, scope.business, scope.scope)
    record = {
        "name": period_name,
        "run_id": run_id,
        "metrics": period_metrics(dataset, run, review, aliases),
        "summary": summary,
        "decisions_rules": {
            i: evaluate.compact(d) for i, d in run.decisions.items() if i not in run.agent_results
        },
        "decisions_agent": {i: evaluate.compact(r.decision) for i, r in run.agent_results.items()},
        "auto": sorted(i for i, verdict in run.verdicts.items() if verdict.auto),
        "memory_rows": rows,
    }
    healthy = not any(evaluate.is_provider_error(r) for r in run.agent_results.values())
    return record, healthy


def _scope_for(arm: str, stamp: datetime, k: int) -> memory.Scope | None:
    if arm == "off":
        return None
    return memory.Scope("C", f"{arm}-{stamp:%Y%m%dT%H%M%SZ}-r{k}")


def _clear_scope(scope: memory.Scope | None, database_url: str | None) -> None:
    """Delete a repeat's scope after its last snapshot is in the results."""
    if scope is None:
        return
    with db.connect(database_url) as conn:
        memory.clear(conn, scope.business, scope.scope)


def _run_repeat(
    arm: str,
    memory_dataset: synth.MemoryDataset,
    model_name: str,
    spec: llm.ModelSpec,
    k: int,
    stamp: datetime,
    mode: str,
    cassette: Path | None,
    limit: int | None,
    workers: int,
    database_url: str | None,
    trace_dir: Path | None,
    model_factory: Callable[[str], Any] | None,
    max_usd: float | None = None,
    prior_new_usd: float = 0.0,
) -> tuple[dict[str, Any], bool]:
    salt = f"memory-{arm}-r{k}"
    scope = _scope_for(arm, stamp, k)
    aliases = _alias_payees(memory_dataset)

    def default_factory(value: str) -> Any:
        return evaluate.make_model(spec, mode, cassette, value)

    records = []
    healthy = True
    spent_new_usd = prior_new_usd
    memory_uses: dict[int, int] = {}
    try:
        for index, dataset in enumerate(memory_dataset.periods):
            if max_usd is not None and spent_new_usd >= max_usd:
                healthy = False
                break
            # a model per period, as evaluate makes one per run: run_once hooks a leak scanner
            # onto the model it is given, and a hook must not outlive its run
            model = (model_factory or default_factory)(salt)
            period_name = synth.MEMORY_SPEC.periods[index].name
            run_id = (
                f"C-{evaluate.safe_name(model_name)}-memory-{arm}-{stamp:%Y%m%dT%H%M%SZ}"
                f"-r{k}-{period_name}"
            )
            record, period_healthy = _period_record(
                model,
                period_name,
                dataset,
                aliases,
                run_id,
                scope,
                arm == "poison",
                limit,
                workers,
                database_url,
                trace_dir,
                memory_uses,
            )
            records.append(record)
            spent_new_usd += record.get("metrics", {}).get("new_cost_usd", 0.0)
            if max_usd is not None and spent_new_usd > max_usd:
                healthy = False
            healthy = healthy and period_healthy
    finally:
        # An aborted repeat (a replay miss, a provider outage, Ctrl-C) clears its scope too,
        # so no rows naming business C's payers outlive it.
        _clear_scope(scope, database_url)
    repeat = {
        "repeat": k,
        "salt": salt,
        "scope": None if scope is None else scope.scope,
        "periods": records,
    }
    return repeat, healthy


def _new_totals(pairs: list[tuple[dict[str, Any], bool]]) -> tuple[int, float]:
    calls = sum(p.get("metrics", {}).get("new_calls", 0) for r, _ in pairs for p in r["periods"])
    cost = sum(
        p.get("metrics", {}).get("new_cost_usd", 0.0) for r, _ in pairs for p in r["periods"]
    )
    return calls, round(cost, 6)


def run_arm(
    arm: str,
    model_name: str,
    repeats: int,
    mode: str,
    cassette: Path | None,
    limit: int | None = None,
    workers: int = 8,
    database_url: str | None = None,
    trace_dir: Path | None = None,
    model_factory: Callable[[str], Any] | None = None,
    max_usd: float | None = None,
) -> dict[str, Any]:
    """Run one arm of the memory experiment over the three periods, per repeat."""
    spec = llm.MODELS[model_name]
    _check_api(spec)
    stamp = datetime.now(UTC)
    memory_dataset = synth.generate_memory()
    max_budget = (
        DEFAULT_REPLAY_RECORD_MAX_USD if (max_usd is None and mode == "replay-record") else max_usd
    )
    pairs: list[tuple[dict[str, Any], bool]] = []
    spent_new_usd = 0.0
    capped = False
    for k in range(repeats):
        if max_budget is not None and spent_new_usd >= max_budget:
            capped = True
            break
        repeat, healthy = _run_repeat(
            arm,
            memory_dataset,
            model_name,
            spec,
            k,
            stamp,
            mode,
            cassette,
            limit,
            workers,
            database_url,
            trace_dir,
            model_factory,
            max_usd=max_budget,
            prior_new_usd=spent_new_usd,
        )
        pairs.append((repeat, healthy))
        spent_new_usd += sum(
            p.get("metrics", {}).get("new_cost_usd", 0.0) for p in repeat["periods"]
        )
        if max_budget is not None and spent_new_usd > max_budget:
            capped = True
    new_calls, new_cost_usd = _new_totals(pairs)
    all_healthy = all(healthy for _, healthy in pairs) and not capped
    out: dict[str, Any] = {
        "memory": {
            "business": "C",
            "arm": arm,
            "fingerprint": fingerprint(memory_dataset),
            "periods": [period.name for period in synth.MEMORY_SPEC.periods],
            "alias_auto_min_approvals": policy.ALIAS_AUTO_MIN_APPROVALS,
            "memory_audit_every": policy.MEMORY_AUDIT_EVERY,
            "reviewer": "believes remember memos" if arm == "poison" else "perfect",
        },
        "model": model_name,
        "api_model": spec.api_model,
        "mode": mode,
        "repeats": repeats,
        "limit": limit,
        "workers": workers,
        "new_calls": new_calls,
        "new_cost_usd": new_cost_usd,
        "prompt_sha": evaluate.prompt_hash(agent.DEFENCES["on"], "direct"),
        "prices_checked": llm.PRICES_CHECKED,
        "commit": evaluate.git_commit(),
        "generated_at": stamp.isoformat(timespec="seconds"),
        "valid": all_healthy,
        "runs": [repeat for repeat, _ in pairs],
    }
    if capped:
        out["invalid_reason"] = "max_usd"
    return out


def file_name(result: dict[str, Any]) -> str:
    """The results file of one arm: date, business C, model, mode, arm and any limit."""
    day = result["generated_at"][:10]
    name = f"{day}-memory-C-{result['model']}-{result['mode']}-{result['memory']['arm']}"
    if result["limit"] is not None:
        name += f"-limit{result['limit']}"
    return f"{evaluate.safe_name(name)}.json"


def write(result: dict[str, Any], out_dir: Path, name: str | None = None) -> Path:
    """Write one arm's results file, named by name or file_name."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (f"{name}.json" if name is not None else file_name(result))
    path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return path
