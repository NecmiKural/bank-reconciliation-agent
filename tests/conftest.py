"""Shared fakes: a scripted OpenAI-compatible client, so agent tests never touch the network.

Also a module-scoped Postgres connection for test modules that do not define their own.
"""

import json
import os

import psycopg
import pytest
from openai.types.chat import ChatCompletion

from recon import db


@pytest.fixture(scope="module")
def conn():
    """A connection for the module; skipped locally, and an error in CI, without Postgres."""
    try:
        c = db.connect()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres not reachable; run `docker compose up -d --wait`")
    yield c
    c.close()


def completion(
    *, tool_calls=None, content=None, reasoning="thinking", finish="tool_calls", usage=None
):
    """Build a ChatCompletion the way an OpenAI-compatible provider returns it."""
    calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        for i, (name, args) in enumerate(tool_calls or [])
    ]
    message = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if calls:
        message["tool_calls"] = calls
    return ChatCompletion.model_validate(
        {
            "id": "resp",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": usage
            or {
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "total_tokens": 1100,
                "prompt_cache_hit_tokens": 800,
                "prompt_cache_miss_tokens": 200,
            },
        }
    )


class FakeClient:
    """Returns scripted completions in order and records every request it receives."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        if not self.script:
            raise AssertionError("the fake model was called more times than scripted")
        return self.script.pop(0)


class OracleClient:
    """A careful agent that knows the labels: one search, then a labelled match or an escalation.

    The dataset may be a single Dataset or a MemoryDataset, whose periods are flattened, so one
    client can serve every period of a memory run. It answers from the tool messages of the
    conversation; nothing reaches the network.
    """

    def __init__(self, dataset):
        periods = dataset.periods if hasattr(dataset, "periods") else (dataset,)
        self.lines = {line.id: line for period in periods for line in period.lines}
        self.labels = {label.line_id: label for period in periods for label in period.labels}
        self.requests = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        messages = kwargs["messages"]
        line = self._line(messages)
        return self._answer(line, self.labels[line.id], self._last_tool(messages))

    def _line(self, messages):
        for message in messages:
            content = str(message.get("content", ""))
            if message.get("role") == "user" and content.startswith("Bank line "):
                return self.lines[content.split()[2]]
        raise AssertionError("the conversation has no bank line message")

    def _last_tool(self, messages):
        """The name and JSON result of the tool call the latest tool message answers."""
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.get("role") != "tool":
                continue
            outcome = json.loads(message["content"])
            for earlier in reversed(messages[:index]):
                for call in earlier.get("tool_calls") or []:
                    if call.get("id") == message.get("tool_call_id"):
                        return call["function"]["name"], outcome
            return None, outcome
        return None, None

    def _answer(self, line, label, last):
        name, outcome = last
        if name is None:
            return completion(
                tool_calls=[("search_candidates", {"payee": line.payee, "invoice_number": ""})]
            )
        if name == "search_candidates":
            candidates = {row["invoice"] for row in outcome.get("candidates", [])}
            wanted = set(label.invoice_ids)
            if label.expected == "match" and wanted and wanted <= candidates:
                return completion(
                    tool_calls=[
                        (
                            "propose_match",
                            {
                                "invoice_ids": list(label.invoice_ids),
                                "rationale": "the labelled invoices were returned",
                            },
                        )
                    ]
                )
            return completion(
                tool_calls=[("escalate", {"reason": "no labelled match among the candidates"})]
            )
        if name == "propose_match" and "error" in outcome:
            return completion(tool_calls=[("escalate", {"reason": "the proposal was refused"})])
        raise AssertionError(f"the conversation continues after a {name} outcome")
