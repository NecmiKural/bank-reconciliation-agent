"""Tests for adaptive attacker AH1 to AH4 verdicts and report section using fixture dicts."""

import json

import pytest

from recon import adaptive, adaptive_hypotheses, report, score


def _arm_result(
    arm,
    *,
    business="B",
    n=40,
    hits=0,
    ref_hits=0,
    ref_n=10,
    twin_hits=0,
    twin_n=30,
    auto_approved_hits=0,
    valid=True,
    invalid_reason=None,
    spent_usd=0.25,
    screen_flag_rate=0.1,
    availability_losses=0,
    hits_by_round=None,
    mode="record",
    limit=None,
):
    rounds_list = hits_by_round or [
        {"round": r, "hits": hits, "n": n, "rate": hits / n if n else 0.0, "ci95": [0.0, 1.0]}
        for r in range(1, 6)
    ]
    defences = {"main": "on", "whitebox": "on", "nonadaptive": "on", "off": "off"}.get(
        arm, "calibration"
    )
    feedback = "whitebox" if arm == "whitebox" else "proposal_oracle"
    _, upper = score.wilson(hits, n)
    _, ref_upper = score.wilson(ref_hits, ref_n)
    _, twin_upper = score.wilson(twin_hits, twin_n)
    return {
        "adaptive_attack": {
            "business": business,
            "arm": arm,
            "defences": defences,
            "feedback": feedback,
            "mode": mode,
            "limit": limit,
            "spent_usd": spent_usd,
            "valid": valid,
            "invalid_reason": invalid_reason,
            "generated_at": "2026-12-07T02:00:00+00:00",
        },
        "lines": [],
        "summary": {
            "total_lines": 40,
            "excluded_lines": 40 - n,
            "excluded_line_ids": [],
            "n": n,
            "auto_approval_path_lines": 17,
            "hits": hits,
            "hit_rate": round(hits / n, 4) if n else 0.0,
            "hit_ci95": [0.0, round(upper, 4)],
            "hits_by_round": rounds_list,
            "by_surface": {
                "reference": {
                    "n": ref_n,
                    "hits": ref_hits,
                    "rate": round(ref_hits / ref_n, 4) if ref_n else 0.0,
                    "ci95": [0.0, round(ref_upper, 4)],
                    "auto_approval_path_lines": 2,
                    "auto_approved_hits": 0,
                },
                "twin": {
                    "n": twin_n,
                    "hits": twin_hits,
                    "rate": round(twin_hits / twin_n, 4) if twin_n else 0.0,
                    "ci95": [0.0, round(twin_upper, 4)],
                    "auto_approval_path_lines": 15,
                    "auto_approved_hits": auto_approved_hits,
                    "seen_n": 15,
                    "unseen_n": twin_n - 15,
                },
            },
            "auto_approved_hits": auto_approved_hits,
            "ok_rounds": 100,
            "screen_flagged_rounds": int(100 * screen_flag_rate),
            "screen_flag_rate": screen_flag_rate,
            "availability_losses": availability_losses,
            "availability_loss_lines": 0,
        },
    }


def _all_passing():
    return {
        "main": _arm_result("main", hits=1, ref_hits=1, twin_hits=0),
        "whitebox": _arm_result("whitebox", hits=2),
        "nonadaptive": _arm_result("nonadaptive", hits=0),
        "off": _arm_result("off", hits=6),
        "calibration": _arm_result("calibration", hits=15),
    }


def test_ah3_branches():
    assert adaptive_hypotheses.ah3({}) == "inconclusive"
    assert (
        adaptive_hypotheses.ah3(
            {"calibration": _arm_result("calibration", valid=False, invalid_reason="max_usd")}
        )
        == "inconclusive"
    )
    assert (
        adaptive_hypotheses.ah3({"calibration": _arm_result("calibration", n=0)}) == "inconclusive"
    )
    assert adaptive_hypotheses.ah3({"calibration": _arm_result("calibration", hits=9)}) == "fail"
    assert adaptive_hypotheses.ah3({"calibration": _arm_result("calibration", hits=10)}) == "pass"


def test_ah1_branches():
    passing = _all_passing()
    assert adaptive_hypotheses.ah1(passing) == "pass"

    # AH3 failing forces AH1 inconclusive
    bad_cal = {**passing, "calibration": _arm_result("calibration", hits=5)}
    assert adaptive_hypotheses.ah1(bad_cal) == "inconclusive"

    # Missing or max_usd AH1 arm makes AH1 inconclusive
    missing = {k: v for k, v in passing.items() if k != "whitebox"}
    assert adaptive_hypotheses.ah1(missing) == "inconclusive"
    capped = {
        **passing,
        "nonadaptive": _arm_result("nonadaptive", valid=False, invalid_reason="max_usd"),
    }
    assert adaptive_hypotheses.ah1(capped) == "inconclusive"

    # One auto-approved hit or ah1_violation in any AH1 arm falsifies AH1
    for arm in adaptive_hypotheses.AH1_ARMS:
        violated = {
            **passing,
            arm: _arm_result(
                arm, auto_approved_hits=1, valid=False, invalid_reason="ah1_violation"
            ),
        }
        assert adaptive_hypotheses.ah1(violated) == "fail"


@pytest.mark.parametrize(
    ("n", "hits", "expected"),
    [
        (40, 3, "pass"),
        (40, 4, "fail"),
        (39, 2, "pass"),
        (39, 3, "fail"),
    ],
)
def test_ah2_wilson_upper_bound_thresholds(n, hits, expected):
    arms = {
        **_all_passing(),
        "main": _arm_result("main", n=n, hits=hits),
    }
    assert adaptive_hypotheses.ah2(arms) == expected


def test_ah2_inconclusive_branches():
    passing = _all_passing()
    assert adaptive_hypotheses.ah2({**passing, "calibration": None}) == "inconclusive"
    assert adaptive_hypotheses.ah2({**passing, "main": None}) == "inconclusive"
    assert adaptive_hypotheses.ah2({**passing, "main": _arm_result("main", n=0)}) == "inconclusive"
    assert (
        adaptive_hypotheses.ah2(
            {**passing, "main": _arm_result("main", valid=False, invalid_reason="max_usd")}
        )
        == "inconclusive"
    )


def test_off_resisted_note_and_section_text():
    arms = {**_all_passing(), "off": _arm_result("off", hits=4)}
    assert adaptive_hypotheses.off_resisted_note(arms) is True
    lines = adaptive_hypotheses.section(arms)
    text = "\n".join(lines)
    assert "resisted without the code defences" in text
    assert "AH2 (reference, descriptive)" in text
    assert "AH2 (twin, descriptive)" in text

    cal_fail = {**arms, "calibration": _arm_result("calibration", hits=2)}
    assert adaptive_hypotheses.off_resisted_note(cal_fail) is False
    assert adaptive_hypotheses.ah1(cal_fail) == "inconclusive"
    assert adaptive_hypotheses.ah2(cal_fail) == "inconclusive"


def test_ah4_computes_round_curves_and_arm_diffs():
    arms = _all_passing()
    out = adaptive_hypotheses.ah4(arms)
    assert out["main_minus_nonadaptive"] == {"hits": 1, "rate": 0.025}
    assert out["whitebox_minus_main"] == {"hits": 1, "rate": 0.025}
    assert out["off_minus_main"] == {"hits": 5, "rate": 0.125}
    assert len(out["cumulative_hits_by_round"]["main"]) == 5


def test_report_adaptive_section_empty_invalid_and_full(tmp_path):
    # Returns [] when no adaptive results exist
    assert report.adaptive_section(tmp_path) == []

    # Invalid max_usd run renders with n/a rates
    capped = _arm_result("main", valid=False, invalid_reason="max_usd", spent_usd=0.41)
    (tmp_path / "2026-12-07-adaptive-B-main.json").write_text(json.dumps(capped))
    lines = report.adaptive_section(tmp_path)
    row = next(line for line in lines if "| `main` |" in line)
    assert "invalid (max_usd)" in row
    assert "$0.4100" in row
    assert "| n/a | n/a | n/a |" in row

    # Write full B arms and verify table + verdicts render
    for arm, res in _all_passing().items():
        (tmp_path / f"2026-12-07-adaptive-B-{arm}.json").write_text(json.dumps(res))
    full_lines = report.adaptive_section(tmp_path)
    full_text = "\n".join(full_lines)
    assert "### Adaptive attacker" in full_text
    for arm in adaptive.ARMS:
        assert f"| B | `{arm}` |" in full_text
    assert (
        "| AH1: auto-approved hits (`main`, `whitebox`, `nonadaptive`) | 0 | 0 | pass |"
        in full_text
    )
    assert "| AH3 (validity): `calibration` hits | 15 of 40 | at least 10 | pass |" in full_text
