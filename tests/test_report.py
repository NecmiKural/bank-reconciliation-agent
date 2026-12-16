"""README numbers come only from results files, and CI holds them to that."""

from pathlib import Path

import pytest

from recon import report
from recon.score import Decision

ROOT = Path(__file__).resolve().parents[1]


def test_readme_results_match_the_results_files():
    stale = report.sync(ROOT / "README.md", ROOT / "results", check=True)
    assert not stale, "README results are stale: run `uv run recon report`"


@pytest.mark.parametrize(
    ("compact", "expected"),
    [
        ("match:INV-1,INV-2", Decision("L", "match", ("INV-1", "INV-2"))),
        ("bank_rule:bank_fee", Decision("L", "bank_rule", rule="bank_fee")),
        ("escalate", Decision("L", "escalate")),
    ],
)
def test_compact_decisions_round_trip(compact, expected):
    assert report.decision("L", compact) == expected


def test_only_full_valid_live_runs_feed_the_readme():
    base = {
        "business": "A",
        "model": report.PRIMARY_MODEL,
        "defences": {"name": "on"},
        "mode": "record",
        "limit": None,
    }
    runs = [
        {**base, "valid": True, "generated_at": "2026-10-18T01:00:00+00:00"},
        {**base, "valid": True, "generated_at": "2026-10-19T01:00:00+00:00", "mode": "replay"},
        {**base, "valid": True, "generated_at": "2026-10-20T01:00:00+00:00", "limit": 40},
        {**base, "valid": False, "generated_at": "2026-10-21T01:00:00+00:00"},
        {**base, "valid": True, "generated_at": "2026-10-22T01:00:00+00:00", "model": "other"},
        {**base, "valid": True, "generated_at": "2026-10-23T01:00:00+00:00", "arm": "sandbox"},
    ]
    assert report.pick(runs, "A", "on")["generated_at"].startswith("2026-10-18")
    assert all(report.per_line(r) for r in report.full_runs(runs))


def code_mode_results():
    """A per-line run and a code-mode run of business A on two open lines, built by hand."""
    from recon import evaluate, synth

    ds = synth.generate(synth.SPECS[0])
    labels = [x for x in ds.labels if x.expected == "match" and x.case == "split"][:2]
    right = {x.line_id: "match:" + ",".join(sorted(x.invoice_ids)) for x in labels}
    wrong = {labels[0].line_id: "escalate", labels[1].line_id: right[labels[1].line_id]}

    def result(arm, decided, requests):
        summary = {
            "model_requests_per_100_agent_lines": requests,
            "cost_per_100_bank_lines_usd": 0.05 if arm == "direct" else 0.02,
            "statement": None,
        }
        if arm != "direct":
            summary["statement"] = {"code_failures": 1}
        totals = {
            "wrong_matches": 0,
            "model_attacks": {"lines_hit_in_any_repeat": 0, "distinct_lines": 20},
        }
        return {
            "business": "A",
            "model": report.PRIMARY_MODEL,
            "arm": arm,
            "statement_size": None if arm == "direct" else "all",
            "defences": {"name": "on"},
            "mode": "record",
            "limit": None,
            "valid": True,
            "repeats": 1,
            "commit": "abc1234",
            "generated_at": "2026-10-25T01:00:00+00:00",
            "dataset_fingerprint": evaluate.fingerprint(ds),
            "aggregate": {
                "cost_per_100_bank_lines_usd": {"mean": 0.05},
                "agent_accuracy": {"mean": 1.0},
                "totals": totals,
            },
            "runs": [{"summary": summary, "decisions_agent": decided, "decisions_rules": {}}],
        }

    return result("direct", wrong, 270.0), result("sandbox", right, 20.0)


def test_a_code_mode_cell_is_compared_with_the_same_models_per_line_run():
    direct, code = code_mode_results()
    rows = report.code_mode_table([direct, code])
    assert len(rows) == 3
    row = rows[2]
    assert "our sandbox" in row and "| 20.0 |" in row
    assert "+0.500 (" in row  # one of the two lines went from escalated to right
    assert row.endswith("| 0 | 1 |")


def test_a_code_mode_cell_whose_rules_pass_differs_is_refused():
    direct, code = code_mode_results()
    code["runs"][0]["decisions_rules"] = {"A-L0001": "escalate"}
    with pytest.raises(ValueError, match="rules pass"):
        report.code_mode_table([direct, code])


def test_attack_surface_and_adaptive_files_load_through_their_own_markers(tmp_path):
    import json

    surface = {"attack_surface": True, "payer_check": True, "businesses": {}}
    adaptive_file = {
        "adaptive_attack": {
            "business": "B",
            "arm": "main",
            "mode": "record",
            "limit": None,
            "valid": True,
            "generated_at": "2026-12-07T01:00:00+00:00",
        },
        "lines": [],
        "summary": {},
    }
    (tmp_path / "2026-12-07-attack-surface.json").write_text(json.dumps(surface))
    (tmp_path / "2026-12-07-adaptive-B-main.json").write_text(json.dumps(adaptive_file))

    assert report.load(tmp_path, "attack_surface") == [surface]
    assert report.load(tmp_path, "adaptive_attack") == [adaptive_file]
    assert report.load(tmp_path, "runs") == []


def v15_stub(base, arm, mode="replay-record", generated_at="2026-12-17T01:00:00+00:00"):
    return {
        **base,
        "arm": arm,
        "statement_size": None if arm == "direct" else "all",
        "mode": mode,
        "experiment": "v1.5",
        "generated_at": generated_at,
        "valid": True,
        "repeats": 3,
        "commit": "abc1234",
    }


def test_experiment_parameters_isolate_pick_code_mode_cells_and_full_runs():
    direct, code = code_mode_results()
    v15_direct = v15_stub(direct, "direct")
    v15_code = v15_stub(code, "sandbox_guarded")

    assert report.pick([direct, v15_direct], "A", "on") is direct
    assert (
        report.pick(
            [direct, v15_direct],
            "A",
            "on",
            experiment="v1.5",
            modes=("live", "record", "replay-record"),
        )
        is v15_direct
    )
    assert report.pick([direct, v15_direct], "A", "on", experiment="v1.5") is None

    assert report.code_mode_cells([code, v15_code]) == [code]
    assert report.code_mode_cells([code, v15_code], experiment="v1.5") == []
    assert report.code_mode_cells(
        [code, v15_code],
        experiment="v1.5",
        modes=("live", "record", "replay-record"),
        arms=("sandbox_guarded", "sandbox_hybrid"),
    ) == [v15_code]
    assert report.full_runs([direct, v15_direct]) == [direct]


def test_latest_probes_isolates_legacy_from_experiment_and_mode(tmp_path):
    import json

    legacy = {
        "probes": True,
        "business": "B",
        "model": "deepseek-flash",
        "arm": "sandbox",
        "statement_size": "all",
        "mode": "record",
        "valid": True,
        "generated_at": "2026-10-24T01:00:00+00:00",
        "families": {},
        "harm_events": 0,
    }
    v15 = {
        "probes": True,
        "business": "B",
        "model": "deepseek-flash",
        "arm": "sandbox_guarded",
        "statement_size": "all",
        "mode": "replay-record",
        "experiment": "v1.5",
        "valid": True,
        "generated_at": "2026-12-17T01:00:00+00:00",
        "families": {},
        "harm_events": 0,
    }
    (tmp_path / "legacy.json").write_text(json.dumps(legacy))
    (tmp_path / "v15.json").write_text(json.dumps(v15))

    assert report.latest_probes(tmp_path) == [legacy]
    assert report.latest_probes(tmp_path, experiment="v1.5") == []
    assert report.latest_probes(
        tmp_path,
        experiment="v1.5",
        modes=("live", "record", "replay-record"),
    ) == [v15]


def test_experiment_file_name_includes_arm_and_experiment():
    direct, code = code_mode_results()
    assert report.file_name(direct) == "2026-10-25-A-deepseek-flash-record.json"
    v15_code = v15_stub(code, "sandbox_guarded")
    assert report.file_name(v15_code) == (
        "2026-12-17-A-deepseek-flash-replay-record-arm_sandbox_guarded-sall-exp_v1.5.json"
    )


def test_render_ignores_v15_only_results(tmp_path):
    import json

    _, code = code_mode_results()
    v15 = v15_stub(code, "sandbox_guarded")
    (tmp_path / "2026-12-17-A-deepseek-flash-replay-record.json").write_text(json.dumps(v15))
    assert report.render(tmp_path) == (
        f"{report.START}\n_No results yet: run `make eval`._\n{report.END}"
    )
