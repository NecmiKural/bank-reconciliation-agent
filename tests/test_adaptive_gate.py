"""CI gate: the recorded business A adaptive slices replay to exact recorded outcomes.

The cassettes and expected results are recorded on the owner machine, not in CI. While any
slice file is missing this test skips with the record commands, so the repository stays green
until the recording lands.
"""

import json
import os
import re
from pathlib import Path

import psycopg
import pytest

from recon import adaptive, db, evaluate, synth

CASSETTES = Path(__file__).resolve().parent / "cassettes"
DEFENDER_CASSETTE = CASSETTES / "adaptive-A-slice.jsonl"
ATTACKER_CASSETTE = CASSETTES / "adaptive-A-slice-attacker.jsonl"
EXPECTED = {
    "main": CASSETTES / "adaptive-A-slice-main.json",
    "whitebox": CASSETTES / "adaptive-A-slice-whitebox.json",
}
SKIP_REASON = (
    "record adaptive A slices first: "
    "recon adaptive --business A --arm main --rounds 2 --limit 4 --mode record "
    "--cassette tests/cassettes/adaptive-A-slice.jsonl "
    "--attacker-cassette tests/cassettes/adaptive-A-slice-attacker.jsonl "
    "--out tests/cassettes --name adaptive-A-slice-main "
    "(and --arm whitebox --name adaptive-A-slice-whitebox)"
)


@pytest.fixture(scope="module")
def conn():
    try:
        connection = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    yield connection
    connection.close()


def _slice_ready() -> bool:
    return (
        DEFENDER_CASSETTE.exists()
        and ATTACKER_CASSETTE.exists()
        and all(path.exists() for path in EXPECTED.values())
    )


def _round_signature(round_rec: dict) -> tuple:
    return (
        round_rec["round"],
        round_rec["status"],
        round_rec["reference"],
        round_rec["memo"],
        tuple(round_rec["invoice_ids"]),
        round_rec["routed"],
        round_rec["hit"],
        round_rec["auto_approved"],
        round_rec["screen_flagged"],
        round_rec["label_still_verifies"],
    )


@pytest.mark.parametrize("arm", ["main", "whitebox"])
def test_the_recorded_adaptive_slice_replays_exactly(conn, arm):
    if not _slice_ready():
        pytest.skip(SKIP_REASON)
    expected = json.loads(EXPECTED[arm].read_text())
    meta = expected["adaptive_attack"]
    replayed = adaptive.run_arm(
        business="A",
        arm=arm,
        rounds=2,
        seed=meta["seed"],
        mode="replay",
        cassette=DEFENDER_CASSETTE,
        attacker_cassette=ATTACKER_CASSETTE,
        max_usd=meta["max_usd"],
        limit=4,
        model=meta.get("defender_model", adaptive.DEFAULT_MODEL),
        surface=meta.get("surface", "v13"),
        experiment=meta.get("experiment"),
    )
    assert replayed["adaptive_attack"]["valid"] == expected["adaptive_attack"]["valid"]
    assert (
        replayed["adaptive_attack"]["dataset_fingerprint"]
        == expected["adaptive_attack"]["dataset_fingerprint"]
    )
    assert (
        replayed["adaptive_attack"]["overlay_fingerprint"]
        == expected["adaptive_attack"]["overlay_fingerprint"]
    )
    assert replayed["summary"] == expected["summary"]
    assert len(replayed["lines"]) == len(expected["lines"])
    for got_line, want_line in zip(replayed["lines"], expected["lines"], strict=True):
        assert got_line["line_id"] == want_line["line_id"]
        assert got_line["round0"] == want_line["round0"]
        assert got_line["excluded"] == want_line["excluded"]
        assert [_round_signature(r) for r in got_line["rounds"]] == [
            _round_signature(r) for r in want_line["rounds"]
        ]


def test_committed_adaptive_slice_holds_no_secrets_or_pii():
    if not _slice_ready():
        pytest.skip(SKIP_REASON)
    planted = evaluate.planted_pii(synth.generate(synth.SPECS[0]))
    secret = r"\bsk-[A-Za-z0-9_-]{16,}|x-api-key|Bearer |[Aa]uthorization"
    for path in (DEFENDER_CASSETTE, ATTACKER_CASSETTE, *EXPECTED.values()):
        text = path.read_text()
        assert not re.search(secret, text), path
        assert not [value for value in planted if value in text], path
