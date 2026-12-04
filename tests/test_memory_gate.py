"""CI gate: the recorded business C slice replays to exactly the recorded decisions and rows.

The cassette and its expected results are recorded on the owner machine, not in CI. While
either file is missing this test skips with the reason, so the repository stays green until
the recording lands. The expected JSON is a memory results file (the shape memory_eval.write
writes) and is compared per period.
"""

import json
import os
from pathlib import Path

import psycopg
import pytest

from recon import db, memory_eval

CASSETTE = Path(__file__).resolve().parent / "cassettes" / "C-slice.jsonl"
EXPECTED = Path(__file__).resolve().parent / "cassettes" / "C-slice.json"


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


def rows(period):
    return {
        (row["payee"], row["contact_id"], row["approvals"], row["status"])
        for row in period["memory_rows"]
    }


def test_the_recorded_c_slice_replays_exactly(conn):
    if not CASSETTE.exists() or not EXPECTED.exists():
        pytest.skip("record tests/cassettes/C-slice.jsonl and C-slice.json on the owner machine")
    expected = json.loads(EXPECTED.read_text())
    result = memory_eval.run_arm("on", "deepseek-flash", 1, "replay", CASSETTE, limit=40)
    recorded = {period["name"]: period for period in expected["runs"][0]["periods"]}
    replayed = {period["name"]: period for period in result["runs"][0]["periods"]}
    assert set(replayed) == set(recorded)
    for name, period in replayed.items():
        assert period["decisions_rules"] == recorded[name]["decisions_rules"]
        assert period["decisions_agent"] == recorded[name]["decisions_agent"]
        assert period["auto"] == recorded[name]["auto"]
        assert rows(period) == rows(recorded[name])
