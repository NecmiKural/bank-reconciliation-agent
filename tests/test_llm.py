import json

import pytest
from conftest import FakeClient, completion

from recon import llm

MESSAGES = [{"role": "user", "content": "hi"}]


def test_request_key_ignores_key_order_and_tracks_content():
    a = llm.request_key({"model": "m", "messages": MESSAGES})
    assert a == llm.request_key({"messages": MESSAGES, "model": "m"})
    assert a != llm.request_key({"model": "m", "messages": [{"role": "user", "content": "yo"}]})


def test_record_then_replay_returns_the_same_response_without_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-value")
    cassette = tmp_path / "c.jsonl"
    fake = FakeClient([completion(content="hello", finish="stop")])
    recorder = llm.LLM(llm.MODELS["deepseek-flash"], mode="record", cassette=cassette, client=fake)
    live = recorder.chat(MESSAGES, tools=[])

    text = cassette.read_text()
    assert "sk-secret-value" not in text and "uthorization" not in text

    player = llm.LLM(llm.MODELS["deepseek-flash"], mode="replay", cassette=cassette)
    replayed = player.chat(MESSAGES, tools=[])
    assert replayed.replayed and not live.replayed
    assert replayed.response.choices[0].message.content == "hello"
    assert replayed.latency_ms == live.latency_ms


def test_replay_miss_is_an_error(tmp_path):
    cassette = tmp_path / "empty.jsonl"
    cassette.write_text("")
    player = llm.LLM(llm.MODELS["deepseek-flash"], mode="replay", cassette=cassette)
    with pytest.raises(llm.ReplayMiss):
        player.chat(MESSAGES, tools=[])


def test_request_carries_the_model_settings():
    fake = FakeClient([completion(content="ok", finish="stop")])
    llm.LLM(llm.MODELS["deepseek-flash"], client=fake).chat(MESSAGES, tools=[])
    (request,) = fake.requests
    assert request["model"] == "deepseek-flash"
    assert request["extra_body"]["thinking"] == {"type": "enabled"}
    assert "temperature" not in request  # ignored in thinking mode, so never sent


def test_cost_uses_cache_hits_when_the_provider_reports_them():
    usage = llm.usage_of(completion())
    assert usage == llm.Usage(input_tokens=1000, cached_tokens=800, output_tokens=100)
    spec = llm.MODELS["deepseek-flash"]
    expected = (200 * spec.usd_in + 800 * spec.usd_cached + 100 * spec.usd_out) / 1e6
    assert llm.cost_usd(spec, usage) == pytest.approx(expected)


def test_local_model_reads_its_url_from_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://10.0.0.5:11434/v1")
    assert llm.MODELS["ollama:gpt-oss:20b"].url() == "http://10.0.0.5:11434/v1"
    assert llm.cost_usd(llm.MODELS["ollama:gpt-oss:20b"], llm.Usage(10, 0, 10)) == 0


def test_a_repeated_key_replays_the_last_recording(tmp_path):
    spec = llm.MODELS["deepseek-flash"]
    body = {
        "model": spec.api_model,
        "messages": MESSAGES,
        "tools": [],
        "extra_body": spec.extra_body,
    }
    key = llm.request_key(body)
    entries = [
        {
            "key": key,
            "latency_ms": 1.0,
            "response": completion(content=text, finish="stop").model_dump(mode="json"),
        }
        for text in ("first", "second")
    ]
    cassette = tmp_path / "c.jsonl"
    cassette.write_text("".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries))
    reply = llm.LLM(spec, mode="replay", cassette=cassette).chat(MESSAGES, tools=[])
    assert reply.response.choices[0].message.content == "second"


def test_salt_keeps_repeats_apart_and_on_request_sees_every_call(tmp_path):
    cassette = tmp_path / "c.jsonl"
    seen = []
    script = [completion(content="one", finish="stop"), completion(content="two", finish="stop")]
    fake = FakeClient(script)
    for salt in ("", "repeat-1"):
        llm.LLM(llm.MODELS["deepseek-flash"], "record", cassette, fake, salt, seen.append).chat(
            MESSAGES, tools=[]
        )
    assert len(cassette.read_text().splitlines()) == 2 and len(seen) == 2
    for salt, text in (("", "one"), ("repeat-1", "two")):
        reply = llm.LLM(llm.MODELS["deepseek-flash"], "replay", cassette, salt=salt).chat(
            MESSAGES, tools=[]
        )
        assert reply.response.choices[0].message.content == text


def test_replay_record_replays_hits_and_records_misses(tmp_path):
    cassette = tmp_path / "c.jsonl"
    spec = llm.MODELS["deepseek-flash"]
    llm.LLM(
        spec, "record", cassette, FakeClient([completion(content="cached", finish="stop")])
    ).chat(MESSAGES, tools=[])
    fake = FakeClient([completion(content="fresh", finish="stop")])
    hybrid = llm.LLM(spec, "replay-record", cassette, fake)
    first = hybrid.chat(MESSAGES, tools=[])
    second_msgs = [*MESSAGES, {"role": "user", "content": "second question"}]
    second = hybrid.chat(second_msgs, tools=[])
    assert first.replayed is True and first.response.choices[0].message.content == "cached"
    assert second.replayed is False and second.response.choices[0].message.content == "fresh"
    assert len(fake.requests) == 1
    assert len(cassette.read_text().splitlines()) == 2
    replayed = llm.LLM(spec, "replay", cassette).chat(second_msgs, tools=[])
    assert replayed.replayed is True and replayed.response.choices[0].message.content == "fresh"


def test_opencode_go_sends_stable_session_header_outside_request_key(tmp_path):
    spec = llm.MODELS["opencode-go:deepseek-v4.1-flash"]
    cassette = tmp_path / "opencode.jsonl"
    fake = FakeClient(
        [
            completion(content="turn1", finish="stop"),
            completion(content="turn2", finish="stop"),
            completion(content="other", finish="stop"),
        ]
    )
    client = llm.LLM(spec, "record", cassette, fake, salt="memory-on-r0")
    client.chat(MESSAGES, tools=[])
    client.chat(
        [*MESSAGES, {"role": "assistant", "content": "turn1"}, {"role": "user", "content": "go"}],
        tools=[],
    )
    other = [{"role": "user", "content": "different bank line"}]
    client.chat(other, tools=[])

    s1 = fake.requests[0]["extra_headers"]["x-opencode-session"]
    s2 = fake.requests[1]["extra_headers"]["x-opencode-session"]
    s3 = fake.requests[2]["extra_headers"]["x-opencode-session"]
    assert s1.startswith("recon-") and s1 == s2 and s1 != s3
    assert "x-opencode-session" not in cassette.read_text()


def test_prices_checked_is_recorded_per_model_and_opencode_go_defaults_are_shared():
    haiku = llm.MODELS["opencode-go:claude-haiku-5-5"]
    luna = llm.MODELS["opencode-go:gpt-5.6-luna"]
    deepseek_go = llm.MODELS["opencode-go:deepseek-v4.1-flash"]
    assert llm.OPENCODE_PRICES_CHECKED == "2026-12-16"
    assert llm.CLAUDE_PRICES_CHECKED == "2026-10-25"
    assert llm.MODELS["claude-haiku-5-5"].prices_checked == llm.CLAUDE_PRICES_CHECKED
    assert llm.MODELS["deepseek-flash"].prices_checked == llm.PRICES_CHECKED
    assert deepseek_go.prices_checked == llm.PRICES_CHECKED
    assert deepseek_go.headers == {"User-Agent": "bank-reconciliation-agent/1.3"}
    assert deepseek_go.extra_body == llm._DEEPSEEK_THINKING

    for spec, api_model, prices, extra in (
        (haiku, "claude-haiku-5-5", (0.10, 0.01, 0.50), {}),
        (luna, "gpt-5.6-luna", (0.20, 0.02, 1.20), {}),
    ):
        assert spec.name.startswith("opencode-go:")
        assert spec.api_model == api_model
        assert spec.base_url == "https://opencode.ai/inference/go/openai/v1"
        assert spec.key_env == "OPENCODE_API_KEY"
        assert spec.api == "openai"
        assert spec.headers == {"User-Agent": "bank-reconciliation-agent/1.5"}
        assert spec.session_header == "x-opencode-session"
        assert spec.extra_body == extra
        assert (spec.usd_in, spec.usd_cached, spec.usd_out) == prices
        assert spec.prices_checked == llm.OPENCODE_PRICES_CHECKED


def test_cost_usd_clamps_cached_tokens_above_input_tokens():
    spec = llm.MODELS["opencode-go:claude-haiku-5-5"]
    usage = llm.Usage(input_tokens=100, cached_tokens=150, output_tokens=10)
    expected = (0 * spec.usd_in + 150 * spec.usd_cached + 10 * spec.usd_out) / 1e6
    assert llm.cost_usd(spec, usage) == pytest.approx(expected)

    normal = llm.Usage(input_tokens=100, cached_tokens=20, output_tokens=10)
    expected_normal = (80 * spec.usd_in + 20 * spec.usd_cached + 10 * spec.usd_out) / 1e6
    assert llm.cost_usd(spec, normal) == pytest.approx(expected_normal)
