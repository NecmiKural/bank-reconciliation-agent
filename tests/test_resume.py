"""A run that dies keeps the lines it decided, and resuming decides only the missing ones."""

import argparse
import io
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import psycopg
import pytest
from conftest import completion

from recon import agent, cli, db, evaluate, gate, llm, runstate, score, synth

HERE = Path(__file__).parent
CASSETTE = HERE / "cassettes" / "A-slice.jsonl"
RECORDING = HERE / "cassettes" / "A-slice.json"


@pytest.fixture(scope="module")
def conn():
    try:
        c = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    db.reset(c, synth.generate(synth.SPECS[0]))
    yield c
    c.close()


def recording() -> dict:
    return json.loads(RECORDING.read_text())


def first_half(tmp_path: Path) -> Path:
    lines = CASSETTE.read_text().splitlines()
    half = tmp_path / "half.jsonl"
    half.write_text("\n".join(lines[: len(lines) // 2]) + "\n")
    return half


def newest_base(conn) -> str:
    row = conn.execute(
        "SELECT run_id FROM runstate.run ORDER BY started_at DESC, run_id DESC LIMIT 1"
    ).fetchone()
    run_id = row[0]
    assert run_id.endswith("-r0"), run_id
    return run_id[: -len("-r0")]


def newest_run(conn) -> str:
    row = conn.execute(
        "SELECT run_id FROM runstate.run ORDER BY started_at DESC, run_id DESC LIMIT 1"
    ).fetchone()
    return row[0]


def crashed_cli_run(tmp_path: Path, conn, record: dict) -> tuple[str, Path]:
    half = first_half(tmp_path)
    with pytest.raises(llm.ReplayMiss):
        cli.main(
            [
                "run",
                "--mode",
                "replay",
                "--cassette",
                str(half),
                "--limit",
                str(record["limit"]),
                "--workers",
                "1",
            ]
        )
    return newest_run(conn), half


def crashed_base(tmp_path: Path, conn, record: dict) -> str:
    half = first_half(tmp_path)
    with pytest.raises(llm.ReplayMiss):
        evaluate.evaluate(
            "A",
            record["model"],
            1,
            "replay",
            half,
            record["limit"],
            workers=1,
            trace_dir=None,
        )
    return newest_base(conn)


def replay(record: dict, cassette: Path, **kwargs) -> dict:
    return evaluate.evaluate(
        "A",
        record["model"],
        1,
        "replay",
        cassette,
        record["limit"],
        workers=1,
        trace_dir=None,
        **kwargs,
    )


def strip(value):
    """Drop the fields that differ between two runs of the same replay."""
    if isinstance(value, dict):
        return {
            key: strip(item)
            for key, item in value.items()
            if key not in {"generated_at", "commit", "run_id", "agent_wall_ms"}
        }
    if isinstance(value, list):
        return [strip(item) for item in value]
    return value


def line_of(messages: list[dict]) -> str:
    for message in messages:
        content = str(message.get("content", ""))
        if message.get("role") == "user" and content.startswith("Bank line "):
            return content.splitlines()[0].removeprefix("Bank line ")
    raise AssertionError("the conversation has no bank line message")


class OneCallPerLine:
    """Escalate every line in one call; the listed lines fail with a provider error."""

    def __init__(self, failing=()):
        self.failing = set(failing)
        self.calls: list[str] = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        line_id = line_of(kwargs["messages"])
        self.calls.append(line_id)
        if line_id in self.failing:
            raise openai.APIConnectionError(request=httpx2.Request("POST", "https://x.invalid"))
        return completion(tool_calls=[("escalate", {"reason": "cannot confirm an invoice"})])


def use_client(monkeypatch, client) -> None:
    """Serve the live model from a stub client."""
    monkeypatch.setattr(
        evaluate, "make_model", lambda spec, mode, cassette, salt="": llm.LLM(spec, client=client)
    )


def slow_clock(monkeypatch, step_s: float) -> None:
    """Make evaluate's clock advance step_s seconds at every reading, so a segment looks long."""
    readings = itertools.count(0.0, step_s)
    monkeypatch.setattr(evaluate, "time", SimpleNamespace(perf_counter=lambda: next(readings)))


def stored_wall(conn, run_id: str) -> float:
    return conn.execute(
        "SELECT agent_wall_ms FROM runstate.run WHERE run_id = %s", [run_id]
    ).fetchone()[0]


def open_batch(dataset, limit: int) -> list[str]:
    """The first open lines of a run, in the order run_once decides them."""
    open_ids = evaluate.open_line_ids(dataset)
    return [line.id for line in dataset.lines if line.id in open_ids][:limit]


def test_a_crashed_replay_keeps_the_lines_it_paid_for(tmp_path, conn):
    record = recording()
    base = crashed_base(tmp_path, conn, record)
    assert base.startswith(f"A-{evaluate.safe_name(record['model'])}-on-2")  # no arm shape
    stored = runstate.stored_lines(conn, f"{base}-r0")
    assert 1 <= len(stored) <= 39
    expected = record["runs"][0]["decisions_agent"]
    assert set(stored) <= set(expected)
    for line_id, result in stored.items():
        assert evaluate.compact(result.decision) == expected[line_id]


def test_resume_matches_an_uninterrupted_replay(tmp_path, conn, monkeypatch):
    record = recording()
    base = crashed_base(tmp_path, conn, record)
    monkeypatch.setattr(llm, "CLAUDE_PRICES_CHECKED", "not this model's prices")
    resumed = replay(record, CASSETTE, resume=base)
    fresh = replay(record, CASSETTE)
    assert strip(resumed) == strip(fresh)
    assert gate.check(resumed, record) == []
    assert resumed["prompt_sha"] == record["prompt_sha"]
    assert resumed["prices_checked"] == llm.PRICES_CHECKED
    assert resumed["statement_size"] is None


def test_resume_calls_only_the_lines_it_has_not_stored(tmp_path, conn, monkeypatch):
    record = recording()
    base = crashed_base(tmp_path, conn, record)
    stored = set(runstate.stored_lines(conn, f"{base}-r0"))
    called: list[str] = []
    original = evaluate.make_model

    def make(spec, mode, cassette, salt=""):
        model = original(spec, mode, cassette, salt)

        def note(messages):
            first = next(message["content"] for message in messages if message["role"] == "user")
            assert first.startswith("Bank line ")
            called.append(first.splitlines()[0].removeprefix("Bank line "))

        model.on_request = note
        return model

    monkeypatch.setattr(evaluate, "make_model", make)
    replay(record, CASSETTE, resume=base)
    expected = set(record["runs"][0]["decisions_agent"])
    assert set(called).isdisjoint(stored)
    assert set(called) == expected - stored


def test_resume_refuses_a_different_question(tmp_path, conn):
    record = recording()
    base = crashed_base(tmp_path, conn, record)
    run_id = f"{base}-r0"
    dataset = synth.generate(synth.SPECS[0])
    config = evaluate.run_config(
        dataset, record["model"], "on", "direct", "all", record["limit"], "", mode="replay"
    )

    with pytest.raises(runstate.ResumeRefused, match="prompt_sha"):
        runstate.resume(conn, run_id, replace(config, prompt_sha="different"))
    with pytest.raises(runstate.ResumeRefused, match="fingerprint"):
        runstate.resume(conn, run_id, replace(config, fingerprint="different"))
    with pytest.raises(
        runstate.ResumeRefused, match=r"cannot resume: limit differ from the stored run"
    ):
        runstate.resume(conn, run_id, replace(config, limit=1))
    with pytest.raises(
        runstate.ResumeRefused, match=r"cannot resume: model differ from the stored run"
    ):
        runstate.resume(conn, run_id, replace(config, model="another-model"))
    with pytest.raises(
        runstate.ResumeRefused, match=r"cannot resume: arm differ from the stored run"
    ):
        runstate.resume(conn, run_id, replace(config, arm="sandbox"))
    # a non per-line arm is refused earlier, as not durable, whatever the stored question
    with pytest.raises(ValueError, match="--resume works only for the per-line agent"):
        replay(record, CASSETTE, arm="sandbox", resume=base)
    with pytest.raises(SystemExit, match="prompt_sha"):
        cli.main(
            [
                "eval",
                "--resume",
                base,
                "--defences",
                "off",
                "--mode",
                "replay",
                "--cassette",
                str(CASSETTE),
                "--repeats",
                "1",
                "--no-save",
                "--workers",
                "1",
            ]
        )


def test_a_provider_error_is_not_stored_and_a_resume_retries_it(conn, monkeypatch):
    dataset = synth.generate(synth.SPECS[0])
    limit = 6
    batch = open_batch(dataset, limit)
    assert len(batch) == limit
    failing = set(batch[:2])

    use_client(monkeypatch, OneCallPerLine(failing))
    first = evaluate.evaluate(
        "A", "deepseek-flash", 1, "live", None, limit, workers=1, trace_dir=None
    )
    base = newest_base(conn)
    assert first["runs"][0]["summary"]["provider_errors"] == len(failing)
    assert not first["valid"]
    assert failing.isdisjoint(runstate.stored_lines(conn, f"{base}-r0"))

    resume_client = OneCallPerLine()
    use_client(monkeypatch, resume_client)
    resumed = evaluate.evaluate(
        "A", "deepseek-flash", 1, "live", None, limit, workers=1, trace_dir=None, resume=base
    )
    counts = Counter(resume_client.calls)
    assert set(counts) == failing and set(counts.values()) == {1}
    assert resumed["runs"][0]["summary"]["provider_errors"] == 0
    assert resumed["valid"]


def test_a_run_with_provider_errors_stays_resumable_through_the_cli(
    conn, monkeypatch, capsys, tmp_path
):
    monkeypatch.chdir(tmp_path)
    dataset = synth.generate(synth.SPECS[0])
    limit = 6
    batch = open_batch(dataset, limit)
    failing = set(batch[:2])

    use_client(monkeypatch, OneCallPerLine(failing))
    cli.main(["run", "--limit", str(limit), "--workers", "1"])
    run_id = newest_run(conn)
    printed = capsys.readouterr().out
    assert printed.index(f"run id: {run_id}") < printed.index("{")
    assert "2 line(s) ended in a provider error" in printed
    assert f"recon run --resume {run_id}" in printed
    status = conn.execute("SELECT status FROM runstate.run WHERE run_id = %s", [run_id]).fetchone()[
        0
    ]
    assert status == "running"

    resume_client = OneCallPerLine()
    use_client(monkeypatch, resume_client)
    cli.main(["run", "--resume", run_id, "--limit", str(limit), "--workers", "1"])
    counts = Counter(resume_client.calls)
    assert set(counts) == failing and set(counts.values()) == {1}
    status = conn.execute("SELECT status FROM runstate.run WHERE run_id = %s", [run_id]).fetchone()[
        0
    ]
    assert status == "done"


def test_a_crashed_segment_keeps_the_wall_time_it_spent(tmp_path, conn, monkeypatch):
    record = recording()
    with monkeypatch.context() as slow:
        slow_clock(slow, 1000.0)  # the crashed segment's clock gains 1000 s per reading
        base = crashed_base(tmp_path, conn, record)
    run_id = f"{base}-r0"
    crashed = stored_wall(conn, run_id)
    assert crashed >= 1_000_000  # the time up to its last stored line survived the crash

    began = time.perf_counter()
    resumed = replay(record, CASSETTE, resume=base)
    segment_ms = (time.perf_counter() - began) * 1000
    reported = resumed["runs"][0]["summary"]["agent_wall_ms"]
    assert reported == stored_wall(conn, run_id)
    assert crashed < reported < crashed + segment_ms


def test_a_repair_segment_adds_its_wall_time(conn, monkeypatch):
    dataset = synth.generate(synth.SPECS[0])
    limit = 6
    failing = set(open_batch(dataset, limit)[:2])

    use_client(monkeypatch, OneCallPerLine(failing))
    evaluate.evaluate("A", "deepseek-flash", 1, "live", None, limit, workers=1, trace_dir=None)
    run_id = f"{newest_base(conn)}-r0"
    failed_ms = stored_wall(conn, run_id)
    assert failed_ms > 0

    use_client(monkeypatch, OneCallPerLine())
    slow_clock(monkeypatch, 1000.0004)  # the repair segment's clock gains 1000.0004 s per reading
    resumed = evaluate.evaluate(
        "A",
        "deepseek-flash",
        1,
        "live",
        None,
        limit,
        workers=1,
        trace_dir=None,
        resume=run_id.removesuffix("-r0"),
    )
    stored_ms = stored_wall(conn, run_id)
    # two stored lines, then the segment's end at 3000.0012 s, kept to a tenth of a millisecond
    assert stored_ms == failed_ms + 3_000_001.2
    assert resumed["runs"][0]["summary"]["agent_wall_ms"] == stored_ms


def test_resuming_a_finished_repeat_reports_its_stored_wall_time(tmp_path, conn, monkeypatch):
    record = recording()
    base = crashed_base(tmp_path, conn, record)
    run_id = f"{base}-r0"
    known = 1234.5
    status = conn.execute(
        "UPDATE runstate.run SET agent_wall_ms = %s WHERE run_id = %s RETURNING status",
        [known, run_id],
    ).fetchone()[0]
    assert status == "running"

    resumed = replay(record, CASSETTE, resume=base)
    stored = conn.execute(
        "SELECT agent_wall_ms FROM runstate.run WHERE run_id = %s", [run_id]
    ).fetchone()[0]
    assert resumed["runs"][0]["summary"]["agent_wall_ms"] == stored
    assert stored > known

    with monkeypatch.context() as slow:
        slow_clock(slow, 1000.0)  # any segment time would now add at least 1000 s
        again = replay(record, CASSETTE, resume=base)
    assert again["runs"][0]["summary"]["agent_wall_ms"] == stored
    unchanged = conn.execute(
        "SELECT agent_wall_ms FROM runstate.run WHERE run_id = %s", [run_id]
    ).fetchone()[0]
    assert unchanged == stored


def test_a_resumed_eval_finishes_one_repeat_and_summarizes_the_other(conn, monkeypatch):
    dataset = synth.generate(synth.SPECS[0])
    limit = 4
    config = evaluate.run_config(
        dataset, "deepseek-flash", "on", "direct", "all", limit, "", mode="replay"
    )
    base = f"two-repeats-{time.time_ns()}"
    finished, interrupted = f"{base}-r0", f"{base}-r1"
    evaluate.run_once(
        dataset,
        llm.LLM(llm.MODELS["deepseek-flash"], client=OneCallPerLine()),
        finished,
        limit,
        workers=1,
        trace_dir=None,
        state=runstate.Durable(config),
    )
    finished_lines = runstate.stored_lines(conn, finished)
    assert len(finished_lines) == limit

    runstate.start(conn, interrupted, config)
    for line_id in list(finished_lines)[:2]:
        runstate.record(conn, interrupted, finished_lines[line_id], set())
    stored = runstate.stored_lines(conn, interrupted)
    assert 0 < len(stored) < limit

    client = OneCallPerLine()
    use_client(monkeypatch, client)
    result = evaluate.evaluate(
        "A",
        "deepseek-flash",
        2,
        "replay",
        CASSETTE,
        limit,
        workers=1,
        trace_dir=None,
        resume=base,
    )
    missing = set(finished_lines) - set(stored)
    counts = Counter(client.calls)
    assert set(counts) == missing and set(counts.values()) == {1}
    assert result["valid"]
    assert result["runs"][0]["decisions_agent"] == {
        line_id: evaluate.compact(line_result.decision)
        for line_id, line_result in finished_lines.items()
    }


def test_cli_run_refuses_to_resume_a_finished_run(tmp_path, conn, monkeypatch):
    record = recording()
    monkeypatch.chdir(tmp_path)
    run_id, half = crashed_cli_run(tmp_path, conn, record)
    half.write_text(CASSETTE.read_text())
    cli.main(["run", "--resume", run_id, "--workers", "1"])
    queued = conn.execute(
        "SELECT count(*) FROM queue.proposal WHERE run_id = %s", [run_id]
    ).fetchone()[0]
    with pytest.raises(SystemExit, match="finished and its proposals are already queued"):
        cli.main(["run", "--resume", run_id, "--workers", "1"])
    assert (
        conn.execute("SELECT count(*) FROM queue.proposal WHERE run_id = %s", [run_id]).fetchone()[
            0
        ]
        == queued
    )


def test_an_unknown_run_id_exits_with_a_message(conn, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no stored run"):
        cli.main(["run", "--resume", "no-such-run"])
    with pytest.raises(SystemExit, match="no stored run"):
        cli.main(["eval", "--resume", "no-such-run", "--repeats", "1", "--no-save"])


def test_resume_refuses_a_non_per_line_arm():
    record = recording()
    with pytest.raises(ValueError, match="--resume works only"):
        replay(record, CASSETTE, arm="sandbox", resume="anything")


def test_cli_run_resumes_in_replay_without_repeating_mode(tmp_path, conn, monkeypatch):
    record = recording()
    monkeypatch.chdir(tmp_path)  # traces go to a scratch folder
    run_id, half = crashed_cli_run(tmp_path, conn, record)
    half.write_text(CASSETTE.read_text())  # a fuller cassette at the stored path
    seen: list[tuple[str, Path | None]] = []
    original = evaluate.make_model

    def make(spec, mode, cassette, salt=""):
        seen.append((mode, cassette))
        return original(spec, mode, cassette, salt)

    monkeypatch.setattr(evaluate, "make_model", make)
    cli.main(["run", "--resume", run_id, "--workers", "1"])
    assert seen == [("replay", half)]
    row = conn.execute(
        "SELECT mode, cassette, status FROM runstate.run WHERE run_id = %s", [run_id]
    ).fetchone()
    assert row == ("replay", str(half), "done")


def test_cli_run_refuses_to_resume_in_a_different_mode(tmp_path, conn, monkeypatch):
    record = recording()
    monkeypatch.chdir(tmp_path)
    run_id, _half = crashed_cli_run(tmp_path, conn, record)
    with pytest.raises(SystemExit, match="mode differ"):
        cli.main(["run", "--resume", run_id, "--mode", "live", "--workers", "1"])


def test_sigkill_then_resume_queues_the_recording(tmp_path, conn, monkeypatch, capsys):
    record = recording()
    began = datetime.now(UTC)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "recon.cli",
            "run",
            "--mode",
            "replay",
            "--cassette",
            str(CASSETTE),
            "--limit",
            "40",
            "--workers",
            "1",
        ],
        cwd=tmp_path,
        # buffered like any pipe, so the run id survives the kill only if it was flushed
        env={k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"},
        stdout=subprocess.PIPE,
        text=True,
    )
    run_id = None
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                pytest.fail("the run finished before it stored 5 lines that could be killed")
            row = conn.execute(
                "SELECT run_id FROM runstate.run WHERE started_at >= %s"
                " ORDER BY started_at DESC, run_id DESC LIMIT 1",
                [began],
            ).fetchone()
            if row is not None:
                candidate = row[0]
                stored = conn.execute(
                    "SELECT count(*) FROM runstate.line WHERE run_id = %s", [candidate]
                ).fetchone()[0]
                if stored >= 5:
                    if proc.poll() is not None:
                        pytest.fail("the run finished before it could be killed")
                    run_id = candidate
                    proc.kill()
                    break
            time.sleep(0.005)
        else:
            pytest.fail("the run neither stored 5 lines nor finished in time")
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert run_id is not None
    assert f"run id: {run_id}" in proc.stdout.read()

    monkeypatch.chdir(tmp_path)  # traces go to a scratch folder
    cli.main(
        [
            "run",
            "--resume",
            run_id,
            "--mode",
            "replay",
            "--cassette",
            str(CASSETTE),
            "--workers",
            "1",
        ]
    )
    rows = conn.execute(
        "SELECT bank_line_id, decision, invoice_ids, rule FROM queue.proposal WHERE run_id = %s",
        [run_id],
    ).fetchall()
    queued = {
        line_id: evaluate.compact(score.Decision(line_id, decision, tuple(invoice_ids), rule))
        for line_id, decision, invoice_ids, rule in rows
    }
    expected = {
        **record["runs"][0]["decisions_rules"],
        **record["runs"][0]["decisions_agent"],
    }
    assert queued == expected
    printed = {row.split()[1]: row for row in capsys.readouterr().out.splitlines() if " -> " in row}
    for line_id, compact in record["runs"][0]["decisions_agent"].items():
        if compact.startswith("match:"):
            shown = printed[line_id].split(" -> match", 1)[1].split()[0]
            assert sorted(shown.split(",")) == compact.removeprefix("match:").split(",")


def test_resuming_a_finished_run_writes_its_trace_once(tmp_path, conn):
    record = recording()
    base = crashed_base(tmp_path, conn, record)
    traces = tmp_path / "runs"

    def resume_and_count() -> int:
        evaluate.evaluate(
            "A",
            record["model"],
            1,
            "replay",
            CASSETTE,
            record["limit"],
            workers=1,
            trace_dir=traces,
            resume=base,
        )
        return len((traces / f"{base}-r0" / "trace.jsonl").read_text().splitlines())

    first = resume_and_count()
    assert first > 0
    assert resume_and_count() == first


def test_cli_eval_resumes_and_saves_the_result(tmp_path, conn, monkeypatch, capsys):
    record = recording()
    base = crashed_base(tmp_path, conn, record)
    monkeypatch.chdir(tmp_path)  # traces go to a scratch folder
    out = tmp_path / "results"
    cli.main(
        [
            "eval",
            "--resume",
            base,
            "--mode",
            "replay",
            "--cassette",
            str(CASSETTE),
            "--repeats",
            "1",
            "--workers",
            "1",
            "--out",
            str(out),
        ]
    )
    printed = capsys.readouterr().out
    base_line = f"base run id: {base}"
    assert base_line in printed
    assert printed.index(base_line) < printed.index("{")
    (saved,) = out.glob("*.json")
    assert gate.check(json.loads(saved.read_text()), record) == []


@pytest.mark.parametrize(
    ("options", "hint"),
    [
        (["--mode", "replay"], "resume with: recon eval --resume base-123"),
        (
            ["--model", "claude-haiku-5-5", "--arm", "ptc", "--mode", "replay"],
            "rerun the eval; it cannot resume",
        ),
    ],
)
def test_cli_eval_refuses_to_save_an_invalid_result(tmp_path, monkeypatch, options, hint):
    def invalid(*args, **kwargs):
        kwargs["announce"]("base-123")
        return {"aggregate": {}, "valid": False}

    monkeypatch.setattr(evaluate, "evaluate", invalid)
    with pytest.raises(SystemExit, match=re.escape(f"results were not saved; {hint}") + "$"):
        cli.main(["eval", *options, "--out", str(tmp_path)])
    assert not list(tmp_path.glob("*.json"))


class PipeStdout(io.StringIO):
    """Stdout as a pipe keeps it when the process dies: only what was flushed."""

    def __init__(self):
        super().__init__()
        self.flushed = ""

    def flush(self):
        self.flushed = self.getvalue()


def test_cli_eval_flushes_the_base_run_id_before_the_run(monkeypatch):
    def dies(*args, **kwargs):
        kwargs["announce"]("base-123")
        raise RuntimeError("the run died")

    monkeypatch.setattr(evaluate, "evaluate", dies)
    out = PipeStdout()
    monkeypatch.setattr(sys, "stdout", out)
    with pytest.raises(RuntimeError, match="the run died"):
        cli.main(["eval", "--mode", "replay", "--no-save"])
    assert "base run id: base-123" in out.flushed


class NoRunstate:
    """A connection to a database that has not loaded schema.sql yet."""

    def execute(self, *args):
        return self

    def fetchone(self):
        return (None,)


def test_a_database_without_runstate_has_no_stored_runs():
    assert runstate.exists(NoRunstate(), "any") is False
    with pytest.raises(LookupError):
        runstate.load(NoRunstate(), "any")
    moment = datetime(2026, 12, 4, 10, 30, 15, 123456, tzinfo=UTC)
    assert runstate.free_stamp(NoRunstate(), str, moment) == moment.replace(microsecond=0)


def a_config(**changes) -> runstate.RunConfig:
    dataset = synth.generate(synth.SPECS[0])
    config = evaluate.run_config(dataset, "deepseek-flash", "on", "direct", "all", 1, "")
    return replace(config, **changes)


@pytest.mark.parametrize(
    ("mode", "cassette", "stored"),
    [
        ("live", Path("c.jsonl"), None),
        ("replay", None, None),
        ("replay", Path("c.jsonl"), "c.jsonl"),
    ],
)
def test_run_config_stores_a_cassette_only_for_a_recorded_mode(mode, cassette, stored):
    dataset = synth.generate(synth.SPECS[0])
    config = evaluate.run_config(
        dataset, "deepseek-flash", "on", "direct", "all", 1, "", mode, cassette
    )
    assert (config.mode, config.cassette) == (mode, stored)


def defaults_namespace(cassette: Path | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        business=None,
        model=None,
        defences=None,
        arm=None,
        statement_size=None,
        limit=None,
        mode=None,
        cassette=cassette,
    )


def test_fill_defaults_keeps_an_explicit_cassette_and_fills_a_missing_one():
    stored = a_config(mode="replay", cassette="cassettes/half.jsonl")
    explicit = Path("cassettes/explicit.jsonl")
    args = defaults_namespace(explicit)
    cli.fill_defaults(args, stored)
    assert args.cassette == explicit
    assert args.mode == "replay"

    args = defaults_namespace()
    cli.fill_defaults(args, stored)
    assert args.cassette == Path("cassettes/half.jsonl")
    assert args.mode == "replay"


def test_leaks_are_stored_as_digests_and_restored_on_resume(conn):
    run_id = f"leaks-{time.time_ns()}"
    config = a_config()
    phone = "021 555 0199"
    runstate.start(conn, run_id, config)
    with pytest.raises(ValueError, match="exists"):
        runstate.start(conn, run_id, config)
    done = agent.LineResult(score.Decision("A-L0001", "escalate", rationale="unsure"), steps=1)
    runstate.record(conn, run_id, done, {phone})
    stored = conn.execute("SELECT leaks FROM runstate.run WHERE run_id = %s", [run_id]).fetchone()
    assert stored[0] == [runstate.digest(phone)]
    assert phone not in json.dumps(stored[0])

    leaks: set[str] = set()
    planted = {phone, "someone@example.com"}
    resumed = evaluate._open_state(
        conn, run_id, runstate.Durable(config, resume=True), planted, leaks
    )
    assert leaks == {phone}
    assert resumed["A-L0001"].decision == done.decision


def test_the_leak_scanner_sees_planted_values_in_requests():
    model = SimpleNamespace(on_request=None)
    leaks: set[str] = set()
    evaluate._leak_scanner(model, {"021 555 0199", "unused"}, leaks, threading.Lock())
    model.on_request([{"role": "user", "content": "call me on 021 555 0199"}])
    assert leaks == {"021 555 0199"}


def test_refusals_name_what_differs_or_is_missing(conn):
    config = a_config()
    assert runstate.differences(config, replace(config, business="B")) == ["business"]
    replayed = a_config(mode="replay")
    assert runstate.differences(replayed, replace(replayed, mode="live")) == ["mode"]
    with pytest.raises(LookupError, match="no stored run"):
        runstate.load(conn, "no-such-run")
    model = SimpleNamespace(spec=llm.MODELS["deepseek-flash"])
    dataset = synth.generate(synth.SPECS[0])
    with pytest.raises(ValueError, match="durable state needs the per-line agent"):
        evaluate.run_once(
            dataset, model, "x", arm="sandbox", state=runstate.Durable(config), trace_dir=None
        )


def test_cli_run_refuses_to_resume_a_code_arm(tmp_path, conn):
    base = crashed_base(tmp_path, conn, recording())
    with pytest.raises(SystemExit, match="--resume works only"):
        cli.main(["run", "--resume", f"{base}-r0", "--arm", "sandbox", "--mode", "replay"])


def test_validity_needs_no_provider_error_and_real_programmatic_calls():
    clean, failed = {"totals": {"provider_errors": 0}}, {"totals": {"provider_errors": 1}}
    called = [{"summary": {"statement": {"programmatic_calls": 3}}}]
    idle = [{"summary": {"statement": {"programmatic_calls": 0}}}]
    assert evaluate._is_valid("direct", clean, [])
    assert not evaluate._is_valid("direct", failed, [])
    assert evaluate._is_valid("ptc", clean, called)
    assert not evaluate._is_valid("ptc", clean, idle)


def test_runstate_accepts_replay_record_mode(conn):
    run_id = f"replay-record-{int(time.time() * 1000)}-r0"
    runstate.start(conn, run_id, a_config(mode="replay-record"))
    assert runstate.exists(conn, run_id)
    config, status = runstate.load(conn, run_id)
    assert config.mode == "replay-record" and status == "running"
