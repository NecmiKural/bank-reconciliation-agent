"""Durable run state: the config of a run and every line it has already decided.

A run persists each line as it completes, in `runstate.line`, so a process that dies keeps
the work it paid for. Resuming checks that the new run asks the same question (same dataset,
model, prompt, defences, arm, limit and mode) and decides only the lines still missing.

The tables live in `runstate`, which `db.reset` does not drop; only the owner connection
writes them, so the agent and reviewer roles never see them.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from recon import agent, score

# The cassette is not compared: a replay may resume against a fuller cassette given explicitly.
RESUME_KEYS = ("fingerprint", "model", "prompt_sha", "defences", "arm", "limit", "mode")


@dataclass(frozen=True)
class RunConfig:
    business: str
    fingerprint: str
    model: str
    prompt_sha: str
    defences: str
    arm: str
    statement_size: str
    limit: int | None
    salt: str
    mode: str = "live"
    cassette: str | None = None


@dataclass(frozen=True)
class Durable:
    config: RunConfig
    resume: bool = False


class ResumeRefused(ValueError):
    """A stored run cannot be resumed because the new run asks a different question."""


class UnknownRun(LookupError):
    """No run is stored under the id a resume named."""


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _table_exists(conn: psycopg.Connection) -> bool:
    return conn.execute("SELECT to_regclass('runstate.run')").fetchone()[0] is not None


def exists(conn: psycopg.Connection, run_id: str) -> bool:
    if not _table_exists(conn):
        return False  # a fresh database has not run schema.sql yet
    return conn.execute(
        "SELECT EXISTS (SELECT FROM runstate.run WHERE run_id = %s)", [run_id]
    ).fetchone()[0]


def start(conn: psycopg.Connection, run_id: str, config: RunConfig) -> None:
    if exists(conn, run_id):
        raise ValueError(f"run {run_id} exists; resume it with --resume")
    conn.execute(
        "INSERT INTO runstate.run (run_id, business, fingerprint, model, prompt_sha, defences,"
        " arm, statement_size, line_limit, salt, mode, cassette)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [
            run_id,
            config.business,
            config.fingerprint,
            config.model,
            config.prompt_sha,
            config.defences,
            config.arm,
            config.statement_size,
            config.limit,
            config.salt,
            config.mode,
            config.cassette,
        ],
    )


def load(conn: psycopg.Connection, run_id: str) -> tuple[RunConfig, str]:
    if not _table_exists(conn):
        raise UnknownRun(f"no stored run {run_id}")
    row = conn.execute(
        "SELECT business, fingerprint, model, prompt_sha, defences, arm, statement_size,"
        " line_limit, salt, mode, cassette, status FROM runstate.run WHERE run_id = %s",
        [run_id],
    ).fetchone()
    if row is None:
        raise UnknownRun(f"no stored run {run_id}")
    *values, status = row
    return RunConfig(*values), status


def differences(stored: RunConfig, current: RunConfig) -> list[str]:
    found = [key for key in RESUME_KEYS if getattr(stored, key) != getattr(current, key)]
    if stored.business != current.business:
        found.append("business")
    return found


def resume(
    conn: psycopg.Connection, run_id: str, current: RunConfig
) -> dict[str, agent.LineResult]:
    stored, _status = load(conn, run_id)
    diffs = differences(stored, current)
    if diffs:
        raise ResumeRefused(
            f"run {run_id} cannot resume: {', '.join(diffs)} differ from the stored run"
        )
    return stored_lines(conn, run_id)


def to_json(result: agent.LineResult) -> dict[str, Any]:
    decision = result.decision
    return {
        "decision": {
            "line_id": decision.line_id,
            "decision": decision.decision,
            "invoice_ids": list(decision.invoice_ids),
            "rule": decision.rule,
            "source": decision.source,
            "rationale": decision.rationale,
            "memory": decision.memory,
        },
        "steps": result.steps,
        "input_tokens": result.input_tokens,
        "cached_tokens": result.cached_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "latency_ms": result.latency_ms,
        "trace": result.trace,
    }


def from_json(data: dict[str, Any]) -> agent.LineResult:
    decision = data["decision"]
    return agent.LineResult(
        decision=score.Decision(
            decision["line_id"],
            decision["decision"],
            tuple(decision["invoice_ids"]),
            decision["rule"],
            decision["source"],
            decision["rationale"],
            decision.get("memory"),
        ),
        steps=data["steps"],
        input_tokens=data["input_tokens"],
        cached_tokens=data["cached_tokens"],
        output_tokens=data["output_tokens"],
        cost_usd=data["cost_usd"],
        latency_ms=data["latency_ms"],
        trace=data["trace"],
    )


def stored_lines(conn: psycopg.Connection, run_id: str) -> dict[str, agent.LineResult]:
    rows = conn.execute(
        "SELECT line_id, result FROM runstate.line WHERE run_id = %s", [run_id]
    ).fetchall()
    return {line_id: from_json(result) for line_id, result in rows}


def agent_wall_ms(conn: psycopg.Connection, run_id: str) -> float:
    """The agent wall time stored for a run (0 for a run that has not stored any line)."""
    row = conn.execute(
        "SELECT agent_wall_ms FROM runstate.run WHERE run_id = %s", [run_id]
    ).fetchone()
    return float(row[0]) if row else 0.0


def record(
    conn: psycopg.Connection,
    run_id: str,
    result: agent.LineResult,
    leaks: set[str],
    base_ms: float = 0.0,
    segment_ms: Callable[[], float] | None = None,
) -> None:
    """Store one line and the segment wall time up to now, in one transaction.

    Lines are stored from worker threads, so GREATEST keeps agent_wall_ms monotone.
    """
    digests = sorted({digest(value) for value in leaks})
    elapsed = base_ms + (segment_ms() if segment_ms is not None else 0.0)
    with conn.transaction():
        conn.execute(
            "INSERT INTO runstate.line (run_id, line_id, result) VALUES (%s, %s, %s)",
            [run_id, result.decision.line_id, Jsonb(to_json(result))],
        )
        conn.execute(
            "UPDATE runstate.run SET leaks = ARRAY(SELECT DISTINCT unnest(leaks || %s::text[])),"
            " agent_wall_ms = GREATEST(agent_wall_ms, %s) WHERE run_id = %s",
            [digests, elapsed, run_id],
        )


def leaked(conn: psycopg.Connection, run_id: str) -> set[str]:
    row = conn.execute("SELECT leaks FROM runstate.run WHERE run_id = %s", [run_id]).fetchone()
    return set(row[0]) if row else set()


def finish(
    conn: psycopg.Connection,
    run_id: str,
    base_ms: float,
    wall_ms: float,
    complete: bool,
    attempted: bool,
) -> float:
    """Close a segment, add its agent wall time and return the cumulative time.

    The run is marked done only when every open line is stored (complete); otherwise it stays
    running, so recon run --resume accepts it and retries the lines that failed. A segment
    that had no line left to decide (attempted false), such as re-summarizing a finished run,
    adds no time.

    NOTE: a dead segment keeps the time up to its last stored line and loses the time after
    it. The upgrade path is a heartbeat that stores elapsed time on a timer.
    """
    status = "done" if complete else "running"
    added = base_ms + (wall_ms if attempted else 0.0)
    row = conn.execute(
        "UPDATE runstate.run SET status = %s, agent_wall_ms = GREATEST(agent_wall_ms, %s),"
        " finished_at = CASE WHEN %s = 'done' THEN now() ELSE finished_at END"
        " WHERE run_id = %s RETURNING agent_wall_ms",
        [status, added, status, run_id],
    ).fetchone()
    return float(row[0])


def free_stamp(
    conn: psycopg.Connection, make_id: Callable[[datetime], str], start: datetime
) -> datetime:
    """Drop microseconds and step one second at a time until make_id is not a stored run.

    Run ids carry a second-resolution stamp, so two runs in one second would otherwise collide.
    """
    stamp = start.replace(microsecond=0)
    while exists(conn, make_id(stamp)):
        stamp += timedelta(seconds=1)
    return stamp
