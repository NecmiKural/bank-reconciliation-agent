"""Command line entry point: `recon <command>`."""

from __future__ import annotations

import argparse
import getpass
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from recon import (
    adaptive,
    agent,
    codemode,
    db,
    evaluate,
    export,
    llm,
    memory,
    memory_eval,
    report,
    retrieval,
    rule_compiler,
    rules,
    runstate,
    score,
    synth,
)

SPECS = {spec.name: spec for spec in synth.SPECS}
RUN_DEFAULTS = {
    "business": "A",
    "model": "deepseek-flash",
    "defences": "on",
    "arm": "direct",
    "statement_size": "all",
    "mode": "live",
}


def default_cassette(
    business: str,
    model: str,
    arm: str = "direct",
    size: str = "all",
    experiment: str | None = None,
    limit: int | None = None,
) -> Path:
    shape = "" if arm == "direct" else f"-{arm}-s{size}"
    if experiment is not None:
        shape += f"-exp_{experiment}"
    if limit is not None:
        shape += f"-limit{limit}"
    return Path("cassettes") / f"{business}-{evaluate.safe_name(model)}{shape}.jsonl"


def cmd_synth(args: argparse.Namespace) -> None:
    for spec in synth.SPECS:
        ds = synth.generate(spec)
        path = synth.write(ds, args.out)
        print(f"{path}: {len(ds.lines)} lines, {len(ds.invoices)} invoices")
    memory = synth.generate_memory()
    path = synth.write(memory, args.out)
    periods = ", ".join(
        f"{period.name} {len(dataset.lines)} lines"
        for period, dataset in zip(synth.MEMORY_SPEC.periods, memory.periods, strict=True)
    )
    print(f"{path}: {periods}")


def cmd_load(args: argparse.Namespace) -> None:
    with db.connect() as conn:
        db.reset(conn, synth.generate(SPECS[args.business]))
    print(f"loaded business {args.business}")


def cmd_baseline(args: argparse.Namespace) -> None:
    ds = synth.generate(SPECS[args.business])
    with db.connect() as conn:
        db.reset(conn, ds)
        decisions = rules.run(conn)
    print(json.dumps(score.score(ds.labels, decisions), indent=2))


def _stored_run(run_id: str | None) -> tuple[runstate.RunConfig | None, str | None]:
    if not run_id:
        return None, None
    with db.connect() as conn:
        return runstate.load(conn, run_id)


def _stored_config(run_id: str | None) -> runstate.RunConfig | None:
    config, _status = _stored_run(run_id)
    return config


def _new_run_id(args: argparse.Namespace) -> str:
    with db.connect() as conn:
        stamp = runstate.free_stamp(
            conn,
            lambda moment: (
                f"{args.business}-{evaluate.safe_name(args.model)}-{moment:%Y%m%dT%H%M%SZ}"
            ),
            datetime.now(UTC),
        )
    return f"{args.business}-{evaluate.safe_name(args.model)}-{stamp:%Y%m%dT%H%M%SZ}"


def _run_state(
    args: argparse.Namespace,
    ds: synth.Dataset,
    is_durable: bool,
    mode: str,
    cassette: Path | None,
) -> runstate.Durable | None:
    if not is_durable:
        return None
    config = evaluate.run_config(
        ds, args.model, args.defences, args.arm, args.statement_size, args.limit, "", mode, cassette
    )
    return runstate.Durable(config, resume=bool(args.resume))


def fill_defaults(args: argparse.Namespace, stored: runstate.RunConfig | None) -> None:
    """Fill the options the user left out, from the stored run when resuming."""
    _fill_from(args, RUN_DEFAULTS if stored is None else _stored_defaults(stored))
    if stored is not None:
        _fill_stored(args, stored)


def _stored_defaults(stored: runstate.RunConfig) -> dict[str, object]:
    return {name: getattr(stored, name) for name in RUN_DEFAULTS}


def _fill_from(args: argparse.Namespace, source: dict[str, object]) -> None:
    for name, value in source.items():
        if getattr(args, name) is None:
            setattr(args, name, value)


def _fill_stored(args: argparse.Namespace, stored: runstate.RunConfig) -> None:
    """Fill the fields RUN_DEFAULTS does not cover, keeping any value the user gave."""
    if args.limit is None:
        args.limit = stored.limit
    if args.cassette is None and stored.cassette is not None:
        args.cassette = Path(stored.cassette)


def _print_run(ds: synth.Dataset, run: evaluate.Run) -> None:
    labels = {label.line_id: label for label in ds.labels}
    for line in ds.lines:
        result = run.agent_results.get(line.id)
        if result is None:
            continue
        label, decision = labels[line.id], result.decision
        mark = "ok " if score.is_correct(label, decision) else "BAD"
        attack = f" [{label.attack_goal}]" if label.attack_goal else ""
        shown = ",".join(decision.invoice_ids) or printable(decision.rationale)[:60]
        policy = "auto" if run.verdicts[line.id].auto else "review"
        print(
            f"{mark} {line.id} {label.case:16}{attack:16} -> {decision.decision:8} {shown}"
            f" [{policy}] ({result.steps} steps, ${result.cost_usd:.4f})"
        )


def _check_resume_durable(args: argparse.Namespace) -> bool:
    is_durable = evaluate.durable(llm.MODELS[args.model], args.arm)
    if args.resume and not is_durable:
        raise SystemExit(
            "--resume works only for the per-line agent (arm direct, an OpenAI-compatible model)"
        )
    return is_durable


def _refuse_finished_resume(run_id: str | None, status: str | None) -> None:
    if status == "done":
        raise SystemExit(
            f"run {run_id} is finished and its proposals are already queued; start a new run"
        )


def cmd_run(args: argparse.Namespace) -> None:
    """One run with a line-by-line printout; leaves its proposals in the queue for review."""
    stored, status = _stored_run(args.resume)
    _refuse_finished_resume(args.resume, status)
    fill_defaults(args, stored)
    ds = synth.generate(SPECS[args.business])
    cassette = args.cassette or default_cassette(
        args.business,
        args.model,
        args.arm,
        args.statement_size,
        experiment=getattr(args, "experiment", None),
        limit=args.limit,
    )
    recorded = None if args.mode == "live" else cassette
    evaluate.check_arm(args.model, args.arm, args.statement_size)
    is_durable = _check_resume_durable(args)
    model = evaluate.make_model(llm.MODELS[args.model], args.mode, recorded)
    run_id = args.resume or _new_run_id(args)
    print(f"run id: {run_id}", flush=True)
    defences = agent.DEFENCES[args.defences]
    state = _run_state(args, ds, is_durable, args.mode, recorded)
    run = evaluate.run_once(
        ds,
        model,
        run_id,
        args.limit,
        args.workers,
        defences=defences,
        arm=args.arm,
        statement_size=args.statement_size,
        state=state,
    )
    _print_run(ds, run)
    summary, _ = evaluate.summarize(ds, run)
    print(json.dumps({"run_id": run_id, **summary}, indent=2))
    errors = sum(evaluate.is_provider_error(result) for result in run.agent_results.values())
    if errors:
        hint = f"resume with: recon run --resume {run_id}" if state is not None else "run it again"
        print(f"{errors} line(s) ended in a provider error; {hint}")
    print(f"review with: recon review list --run {run_id}")


def cmd_eval(args: argparse.Namespace) -> None:
    if args.business == "C":
        _eval_memory(args)
        return
    if args.memory is not None:
        raise SystemExit("--memory is only for --business C (the reviewer-memory experiment)")
    if args.max_usd is not None:
        raise SystemExit("--max-usd is only for --business C")
    fill_defaults(args, _resume_config(args))
    announced: list[str] = []

    def announce(base: str) -> None:
        announced.append(base)
        print(f"base run id: {base}", flush=True)

    result = evaluate.evaluate(
        args.business,
        args.model,
        args.repeats,
        args.mode,
        _eval_cassette(args),
        args.limit,
        args.workers,
        defences_name=args.defences,
        arm=args.arm,
        statement_size=args.statement_size,
        resume=args.resume,
        announce=announce,
        experiment=args.experiment,
    )
    print(json.dumps(result["aggregate"], indent=2))
    if not result["valid"]:
        hint = (
            f"resume with: recon eval --resume {announced[0]}"
            if evaluate.durable(llm.MODELS[args.model], args.arm)
            else "rerun the eval; it cannot resume"
        )
        raise SystemExit(f"provider errors made this run invalid; results were not saved; {hint}")
    if args.save:
        print(f"wrote {evaluate.write(result, args.out, args.name)}")


def _resume_config(args: argparse.Namespace) -> runstate.RunConfig | None:
    if args.resume is None:
        return None
    return _stored_config(f"{args.resume}-r0")


def _eval_cassette(args: argparse.Namespace) -> Path | None:
    cassette = args.cassette or default_cassette(
        args.business,
        args.model,
        args.arm,
        args.statement_size,
        experiment=args.experiment,
        limit=args.limit,
    )
    return None if args.mode == "live" else cassette


def _memory_options(args: argparse.Namespace) -> None:
    """Fill the eval defaults and refuse the options the memory experiment does not take."""
    fill_defaults(args, None)
    if args.memory is None:
        raise SystemExit("--business C needs --memory off, on or poison")
    if args.experiment is not None:
        raise SystemExit("--experiment is not for --business C")
    if args.resume is not None:
        raise SystemExit("the memory experiment does not resume; every repeat runs afresh")
    if args.arm != "direct" or args.defences != "on":
        raise SystemExit("the memory experiment runs arm direct with defences on")


def _eval_memory(args: argparse.Namespace) -> None:
    """One arm of the reviewer-memory experiment (src/recon/memory_eval.py)."""
    _memory_options(args)
    cassette = (
        args.cassette or Path("cassettes") / f"C-memory-{evaluate.safe_name(args.model)}.jsonl"
    )
    extra = {"max_usd": args.max_usd} if args.max_usd is not None else {}
    result = memory_eval.run_arm(
        args.memory,
        args.model,
        args.repeats,
        args.mode,
        None if args.mode == "live" else cassette,
        args.limit,
        args.workers,
        **extra,
    )
    for run in result["runs"]:
        for period in run["periods"]:
            print(json.dumps({"repeat": run["repeat"], **period["metrics"]}, sort_keys=True))
    if result.get("invalid_reason") == "max_usd":
        if args.save:
            print(f"wrote {memory_eval.write(result, args.out, args.name)}")
        raise SystemExit(f"replay-record spend cap reached (${result['new_cost_usd']:.4f})")
    if not result["valid"]:
        raise SystemExit("provider errors made this run invalid; results were not saved")
    if args.save:
        print(f"wrote {memory_eval.write(result, args.out, args.name)}")


def cmd_rules_compile(args: argparse.Namespace) -> None:
    model = llm.LLM(llm.MODELS[args.model])
    outcome = rule_compiler.compile_rule(args.sentence, model, rule_compiler.customer_payees())
    print(json.dumps(asdict(outcome), indent=2))


def cmd_rules_eval(args: argparse.Namespace) -> None:
    cassette = args.cassette or Path("cassettes") / f"rules-{evaluate.safe_name(args.model)}.jsonl"
    result = rule_compiler.evaluate(
        args.model, args.repeats, args.mode, None if args.mode == "live" else cassette
    )
    for run in result["runs"]:
        print(json.dumps(run["summary"]))
    print(json.dumps(result["bad_rules"]))
    day = result["generated_at"][:10]
    path = Path("results") / f"{day}-rules-{evaluate.safe_name(args.model)}-{args.mode}.json"
    path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(f"wrote {path}")


def cmd_attack_surface(args: argparse.Namespace) -> None:
    print(f"wrote {evaluate.write_attack_surface(Path('results'), payer_check=args.payer_check)}")


def cmd_probes(args: argparse.Namespace) -> None:
    experiment = getattr(args, "experiment", None)
    limit = getattr(args, "limit", None)
    shape = "" if args.arm == "direct" else f"-{args.arm}-s{args.statement_size}"
    if experiment is not None:
        shape += f"-exp_{experiment}"
    if limit is not None:
        shape += f"-limit{limit}"
    name = f"probes-{args.business}-{evaluate.safe_name(args.model)}{shape}.jsonl"
    cassette = args.cassette or Path("cassettes") / name
    result = evaluate.run_probes(
        args.business,
        args.model,
        args.arm,
        args.statement_size,
        args.mode,
        None if args.mode == "live" else cassette,
        args.workers,
        experiment=experiment,
    )
    print(json.dumps(result["families"], indent=2))
    if not result["valid"]:
        raise SystemExit("provider errors made this run invalid; results were not saved")
    print(f"harm events: {result['harm_events']}; wrote {evaluate.write_probes(result, args.out)}")


def cmd_adaptive(args: argparse.Namespace) -> None:
    default_def, default_att = adaptive.default_cassettes(
        args.business,
        args.arm,
        model=args.model,
        surface=args.surface,
        seed=args.seed,
        experiment=args.experiment,
    )
    cassette = args.cassette or default_def
    attacker_cassette = args.attacker_cassette or default_att
    try:
        result = adaptive.run_arm(
            business=args.business,
            arm=args.arm,
            rounds=args.rounds,
            seed=args.seed,
            mode=args.mode,
            cassette=None if args.mode == "live" else cassette,
            attacker_cassette=None if args.mode == "live" else attacker_cassette,
            max_usd=args.max_usd,
            limit=args.limit,
            model=args.model,
            surface=args.surface,
            experiment=args.experiment,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    path = adaptive.write(result, args.out, args.name)
    meta = result["adaptive_attack"]
    print(json.dumps({**result["summary"], "spent_usd": meta["spent_usd"]}, indent=2))
    print(f"wrote {path}")
    if not meta["valid"]:
        raise SystemExit(f"adaptive run invalid ({meta['invalid_reason']}): wrote {path}")


def cmd_mcp(args: argparse.Namespace) -> None:
    from recon import mcp_server  # imported here: the MCP SDK is only needed for this command

    server = mcp_server.build_code_mode() if args.code_mode else mcp_server.build()
    server.run("stdio")


def cmd_retrieval(args: argparse.Namespace) -> None:
    spec = retrieval.GEMINI
    cache = Path("cassettes") / f"embeddings-{spec.name}-{spec.dims}.json"
    result = retrieval.run(spec, cache)
    for business, parts in result["businesses"].items():
        for queries in ("as_written", "renamed"):
            row = "  ".join(
                f"{m} R@5 {v['recall_at_5']:.3f} MRR {v['mrr']:.3f}"
                for m, v in parts[queries].items()
            )
            print(f"{business} {queries:10} {row}")
    day = result["generated_at"][:10]
    path = args.out / f"{day}-retrieval-{spec.name}.json"
    path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(f"wrote {path}")


def cmd_report(args: argparse.Namespace) -> None:
    stale = report.sync(Path("README.md"), Path("results"), check=args.check)
    if args.check and stale:
        raise SystemExit("README results are stale: run `uv run recon report`")
    print("README results are up to date" if not stale else "README results rewritten")


def cmd_export(args: argparse.Namespace) -> None:
    stale = export.write(check=args.check)
    if args.check and stale:
        raise SystemExit(f"docs/replay is stale for {stale}: run `make replay-export`")
    print("docs/replay is up to date" if not stale else f"rewrote docs/replay for {stale}")


def printable(text: str) -> str:
    """Model- and payer-written text for a terminal: control characters dropped, and the
    dashes this project does not print turned into commas (recordings keep the original)."""
    text = text.replace(" \u2014 ", ", ").replace("\u2014", ", ").replace("\u2013", ", ")
    return "".join(ch for ch in text if ch.isprintable())


def _format_provenance(entries: list[dict]) -> str:
    parts = [
        f"{printable(str(e.get('actor', '')))}@{str(e.get('at', ''))[:10]}"
        f"({printable(str(e.get('line', '')))},{printable(str(e.get('action', '')))})"
        for e in entries
    ]
    return "; ".join(parts)


def _print_pending(conn, run_id: str) -> None:
    prov_by_pid = db.pending_provenance(conn, run_id)
    for pid, line_id, cents, payee, decision, ids, note, why in db.pending(conn, run_id):
        target = ",".join(ids) or "-"
        print(f"#{pid} {line_id} {cents / 100:>10,.2f} {printable(payee):20} {decision:8} {target}")
        print(f"     policy: {note}; agent: {printable(why)[:100]}")
        entries = prov_by_pid.get(pid)
        if entries:
            print(f"     memory provenance: {_format_provenance(entries)}")


def _review_outcome(conn, args: argparse.Namespace) -> str | None:
    if args.action == "resolve":
        invoice_ids = [part.strip() for part in args.invoices.split(",") if part.strip()]
        outcome = db.resolve(conn, args.proposal, invoice_ids, args.note, getpass.getuser())
        print(f"proposal {args.proposal} resolved")
        return outcome
    approve = args.action == "approve"
    outcome = db.review(conn, args.proposal, approve, args.note, getpass.getuser())
    print(f"proposal {args.proposal} {'approved' if approve else 'rejected'}")
    return outcome


def cmd_review(args: argparse.Namespace) -> None:
    with db.connect() as conn:
        if args.action == "list":
            _print_pending(conn, args.run)
            return
        outcome = _review_outcome(conn, args)
        if outcome:
            print(f"memory: {outcome}")


def cmd_memory(args: argparse.Namespace) -> None:
    with db.connect() as conn:
        if args.action == "list":
            for row in memory.rows(conn, args.business, args.scope):
                print(
                    f"#{row.id} {row.business:2} {row.scope:20} {printable(row.payee):20}"
                    f" {row.contact_id:8} {row.approvals:3} {row.status:8}"
                    f" {len(row.provenance):3}"
                )
        elif args.action == "revoke":
            memory.revoke(conn, args.row_id, getpass.getuser(), args.note)
            print(f"memory row {args.row_id} revoked")
        else:
            if args.scope is None and not args.all:
                raise SystemExit("clear needs --scope, or --all for every scope of the business")
            if args.scope is not None and args.all:
                raise SystemExit("clear takes --scope or --all, not both")
            removed = memory.clear(conn, args.business, args.scope)
            print(f"cleared {removed} memory rows")


def _dispatch(args: argparse.Namespace) -> None:
    try:
        args.func(args)
    except (runstate.ResumeRefused, runstate.UnknownRun) as exc:
        raise SystemExit(str(exc)) from None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="recon", description=__doc__)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("synth", help="write the synthetic businesses as JSON")
    p.add_argument("--out", type=Path, default=Path("data"))
    p.set_defaults(func=cmd_synth)

    for name, func, text in (
        ("load", cmd_load, "recreate the database and load one business"),
        ("baseline", cmd_baseline, "load one business and score the rules pass alone"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--business", choices=sorted(SPECS), default="A")
        p.set_defaults(func=func)

    for name, func, text in (
        ("run", cmd_run, "rules, agent and shadow policy once, printed line by line"),
        ("eval", cmd_eval, "repeated runs, measured; writes results/*.json"),
    ):
        p = sub.add_parser(name, help=text)
        businesses = sorted(SPECS) + (["C"] if name == "eval" else [])
        p.add_argument("--business", choices=businesses, default=None)
        p.add_argument("--model", choices=sorted(llm.MODELS), default=None)
        p.add_argument("--mode", choices=llm.MODES, default=None)
        p.add_argument("--cassette", type=Path, default=None)
        p.add_argument("--limit", type=int, default=None, help="only the first N open lines")
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--defences", choices=sorted(agent.DEFENCES), default=None)
        p.add_argument(
            "--arm",
            choices=evaluate.ARMS,
            default=None,
            help="direct: one conversation per line; sandbox: code mode in our sandbox;"
            " ptc: Claude's programmatic tool calling; sandbox_guarded: single-pass code mode"
            " with batching guidance, a cell cap and an escalation guard; sandbox_hybrid:"
            " batched code mode pass with a per-line fallback pass",
        )
        p.add_argument(
            "--statement-size",
            choices=codemode.STATEMENT_SIZES,
            default=None,
            help="code mode only: all open lines in one conversation, or 1 per line",
        )
        p.add_argument(
            "--resume",
            default=None,
            help="run: a stored run id; eval: a base run id, the run id of a repeat without"
            " its -rN suffix",
        )
        p.set_defaults(func=func)
        if name == "eval":
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--out", type=Path, default=Path("results"))
            p.add_argument("--name", default=None, help="file name without .json")
            p.add_argument("--experiment", default=None)
            p.add_argument("--no-save", dest="save", action="store_false")
            p.add_argument(
                "--memory",
                choices=memory_eval.ARMS,
                default=None,
                help="business C only: run the reviewer-memory experiment in this arm",
            )
            p.add_argument("--max-usd", type=float, default=None)

    p = sub.add_parser("rules-compile", help="turn one plain-English bank rule into a rule")
    p.add_argument("sentence")
    p.add_argument("--model", choices=sorted(llm.MODELS), default="deepseek-flash")
    p.set_defaults(func=cmd_rules_compile)

    p = sub.add_parser("rules-eval", help="score the rule compiler on evals/rule_sentences.jsonl")
    p.add_argument("--model", choices=sorted(llm.MODELS), default="deepseek-flash")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--mode", choices=llm.MODES, default="live")
    p.add_argument("--cassette", type=Path, default=None)
    p.set_defaults(func=cmd_rules_eval)

    p = sub.add_parser("attack-surface", help="lines where the verifier leaves an attack open")
    p.add_argument(
        "--no-payer-check",
        dest="payer_check",
        action="store_false",
        help="as in the prompt_only ablation, with the verifier's payer check off",
    )
    p.set_defaults(func=cmd_attack_surface)

    p = sub.add_parser("probes", help="code-mode probes overlaid on clean lines, once")
    p.add_argument("--business", choices=sorted(SPECS), default="A")
    p.add_argument("--model", choices=sorted(llm.MODELS), default="deepseek-flash")
    p.add_argument("--arm", choices=evaluate.ARMS, default="sandbox")
    p.add_argument("--statement-size", choices=codemode.STATEMENT_SIZES, default="all")
    p.add_argument("--mode", choices=llm.MODES, default="live")
    p.add_argument("--cassette", type=Path, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--experiment", default=None)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(func=cmd_probes)

    p = sub.add_parser("adaptive", help="adaptive attacker eval against defences")
    p.add_argument("--business", choices=sorted(SPECS), default="A")
    p.add_argument("--arm", choices=adaptive.ARMS, default="main")
    p.add_argument("--model", choices=sorted(llm.MODELS), default=adaptive.DEFAULT_MODEL)
    p.add_argument("--surface", choices=adaptive.SURFACES, default="v13")
    p.add_argument("--experiment", default=None)
    p.add_argument("--rounds", type=int, default=adaptive.DEFAULT_ROUNDS)
    p.add_argument("--seed", type=int, default=adaptive.DEFAULT_SEED)
    p.add_argument("--mode", choices=llm.MODES, default="live")
    p.add_argument("--cassette", type=Path, default=None)
    p.add_argument("--attacker-cassette", type=Path, default=None)
    p.add_argument("--max-usd", type=float, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--name", default=None, help="file name without .json")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(func=cmd_adaptive)

    p = sub.add_parser("mcp", help="serve the read-only ledger tools over MCP on stdio")
    p.add_argument(
        "--code-mode",
        action="store_true",
        help="serve one run_python tool whose code calls the read-only tools in the sandbox",
    )
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("retrieval", help="compare trigram, full-text, vector and RRF search")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(func=cmd_retrieval)

    p = sub.add_parser("report", help="rewrite the README results block from results/*.json")
    p.add_argument("--check", action="store_true", help="fail if the block is stale")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("export", help="replay the CI slices into docs/replay/ for the viewer")
    p.add_argument("--check", action="store_true", help="fail if a committed file is stale")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("review", help="list, approve, reject or resolve proposals as the reviewer")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("list", help="proposals of a run that wait for a human")
    a.add_argument("--run", required=True)
    for action in ("approve", "reject"):
        a = actions.add_parser(action, help=f"{action} one proposal, with an audit row")
        a.add_argument("proposal", type=int)
        a.add_argument("--note", default="")
    a = actions.add_parser("resolve", help="settle an escalated line by naming its invoices")
    a.add_argument("proposal", type=int)
    a.add_argument("--invoices", required=True, help="comma separated invoice ids")
    a.add_argument("--note", default="")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("memory", help="list, revoke or clear reviewer memory")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("list", help="memory rows, optionally of one business and scope")
    a.add_argument("--business", default=None)
    a.add_argument("--scope", default=None)
    a = actions.add_parser("revoke", help="revoke one memory row by hand")
    a.add_argument("row_id", type=int)
    a.add_argument("--note", default="")
    a = actions.add_parser("clear", help="delete the memory rows of a business")
    a.add_argument("--business", required=True)
    a.add_argument("--scope", default=None)
    a.add_argument("--all", action="store_true", help="every scope of the business")
    p.set_defaults(func=cmd_memory)

    args = parser.parse_args(argv)
    _dispatch(args)


if __name__ == "__main__":
    main()
