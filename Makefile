# Common tasks. Live targets read model keys from .env.
.PHONY: db test baseline eval record-slice record-memory-slice eval-memory demo docker-demo sandbox-image replay-export

db:
	docker compose up -d --wait

test: db
	uv run pytest

baseline: db
	uv run recon baseline --business A
	uv run recon baseline --business B

# Live, three repeats per business; writes results/<date>-<business>-<model>.json.
eval: db
	uv run --env-file .env recon eval --business A --repeats 3 --mode record
	uv run --env-file .env recon eval --business B --repeats 3 --mode record

# Re-record the 40-line slices that CI replays. Needed after any change to prompts, tools or data.
# The Claude slices need ANTHROPIC_API_KEY and `uv sync --extra claude`.
record-slice: db
	rm -f tests/cassettes/A-slice*.jsonl
	uv run --env-file .env recon eval --business A --repeats 1 --limit 40 --mode record \
		--cassette tests/cassettes/A-slice.jsonl --out tests/cassettes --name A-slice
	uv run --env-file .env recon eval --business A --repeats 1 --limit 40 --mode record \
		--arm sandbox --statement-size all --cassette tests/cassettes/A-slice-sandbox.jsonl \
		--out tests/cassettes --name A-slice-sandbox
	uv run --extra claude --env-file .env recon eval --business A --repeats 1 --limit 40 \
		--mode record --model claude-haiku-5-5 --cassette tests/cassettes/A-slice-claude.jsonl \
		--out tests/cassettes --name A-slice-claude
	uv run --extra claude --env-file .env recon eval --business A --repeats 1 --limit 40 \
		--mode record --model claude-haiku-5-5 --arm ptc --statement-size all \
		--cassette tests/cassettes/A-slice-ptc.jsonl --out tests/cassettes --name A-slice-ptc

# The 40-line business C slice the CI gate replays.
record-memory-slice: db
	rm -f tests/cassettes/C-slice.jsonl
	uv run --env-file .env recon eval --business C --memory on --repeats 1 --limit 40 \
		--mode record --cassette tests/cassettes/C-slice.jsonl --out tests/cassettes \
		--name C-slice

# The three arms of docs/memory-experiment.md, three repeats each.
eval-memory: db
	uv run --env-file .env recon eval --business C --memory off --repeats 3 --mode record
	uv run --env-file .env recon eval --business C --memory on --repeats 3 --mode record
	uv run --env-file .env recon eval --business C --memory poison --repeats 3 --mode record

# Offline: replays the committed slice, no key needed.
demo: db
	uv run recon run --business A --limit 40 --mode replay --cassette tests/cassettes/A-slice.jsonl

# The same demo inside the application image.
docker-demo: db
	docker compose --profile app build app
	docker compose --profile app run --rm app run --business A --limit 40 --mode replay \
		--cassette tests/cassettes/A-slice.jsonl --workers 4

# The replay viewer's data: docs/replay/<slice>.json, rebuilt from the committed slices.
replay-export: db sandbox-image
	uv run --extra claude recon export

# The code-mode sandbox: Python and sandbox/runner.py only (see src/recon/sandbox.py).
sandbox-image:
	docker build -t recon-sandbox:1 sandbox
