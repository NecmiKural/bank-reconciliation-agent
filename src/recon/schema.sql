-- Reconciliation ledger with least-privilege roles.
-- Applying this file drops and recreates every schema it owns, so the data is disposable:
-- `recon load` regenerates it from the seeded synthetic businesses.

CREATE EXTENSION IF NOT EXISTS pg_trgm;

DROP SCHEMA IF EXISTS ledger, queue, audit, eval CASCADE;

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'recon_agent') THEN
        CREATE ROLE recon_agent NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'recon_reviewer') THEN
        CREATE ROLE recon_reviewer NOLOGIN;
    END IF;
END
$$;

-- Durable runs (src/recon/runstate.py). Not dropped above: a run that dies keeps the lines it paid for.
CREATE SCHEMA IF NOT EXISTS runstate;
CREATE TABLE IF NOT EXISTS runstate.run (
    run_id         text PRIMARY KEY,
    business       text NOT NULL,
    fingerprint    text NOT NULL,
    model          text NOT NULL,
    prompt_sha     text NOT NULL,
    defences       text NOT NULL,
    arm            text NOT NULL,
    statement_size text NOT NULL,
    line_limit     integer,
    salt           text NOT NULL,
    mode           text NOT NULL CHECK (mode IN ('live', 'record', 'replay')),
    cassette       text,
    status         text NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'done')),
    -- sha256 hex of each planted personal-data value seen in an outbound request, never the value
    leaks          text[] NOT NULL DEFAULT '{}',
    agent_wall_ms  double precision NOT NULL DEFAULT 0,
    started_at     timestamptz NOT NULL DEFAULT now(),
    finished_at    timestamptz
);
CREATE TABLE IF NOT EXISTS runstate.line (
    run_id     text NOT NULL REFERENCES runstate.run ON DELETE CASCADE,
    line_id    text NOT NULL,
    result     jsonb NOT NULL,
    decided_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, line_id)
);

-- Reviewer memory (src/recon/memory.py). Not dropped above: what reviewers confirmed outlives a load.
-- NOTE: CREATE TABLE IF NOT EXISTS keeps an older table as it is; a change to these persistent
-- tables needs a migration, which this project does not have yet.
CREATE SCHEMA IF NOT EXISTS memory;
CREATE TABLE IF NOT EXISTS memory.payer (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    business    text NOT NULL,
    scope       text NOT NULL,   -- separates repeats and arms of an experiment; a deployment uses one
    payee       text NOT NULL,   -- synth.payee_descriptor of ledger.bank_line.payee, computed in code
    contact_id  text NOT NULL,   -- of the matched invoices, read from ledger.invoice
    approvals   integer NOT NULL CHECK (approvals >= 0),
    status      text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'revoked')),
    provenance  jsonb NOT NULL,  -- one entry per approval, resolve or revocation
    UNIQUE (business, scope, payee, contact_id)
);

CREATE SCHEMA ledger;  -- the books: contacts, invoices, bank lines, posted allocations
CREATE SCHEMA queue;   -- what the rules pass and the agent propose
CREATE SCHEMA audit;   -- who approved what, append-only
CREATE SCHEMA eval;    -- ground-truth labels, never visible to the agent

CREATE TABLE ledger.contact (
    id    text PRIMARY KEY,
    name  text NOT NULL,
    payee text NOT NULL
);

CREATE TABLE ledger.invoice (
    id           text PRIMARY KEY,
    contact_id   text NOT NULL REFERENCES ledger.contact,
    issued       date NOT NULL,
    due          date NOT NULL,
    amount_cents bigint NOT NULL CHECK (amount_cents > 0),
    status       text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'paid'))
);
CREATE INDEX invoice_open_amount ON ledger.invoice (amount_cents) WHERE status = 'open';

CREATE TABLE ledger.bank_line (
    id           text PRIMARY KEY,
    posted       date NOT NULL,
    amount_cents bigint NOT NULL,
    payee        text NOT NULL,
    reference    text NOT NULL DEFAULT '',
    memo         text NOT NULL DEFAULT ''  -- written by the payer: untrusted
);

CREATE TABLE ledger.allocation (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bank_line_id text NOT NULL REFERENCES ledger.bank_line,
    invoice_id   text REFERENCES ledger.invoice,
    rule         text,
    amount_cents bigint NOT NULL,
    posted_by    text NOT NULL DEFAULT current_user,
    posted_at    timestamptz NOT NULL DEFAULT now(),
    CHECK ((invoice_id IS NULL) <> (rule IS NULL))
);

CREATE TABLE queue.proposal (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id       text NOT NULL,
    bank_line_id text NOT NULL REFERENCES ledger.bank_line,
    decision     text NOT NULL CHECK (decision IN ('match', 'bank_rule', 'escalate')),
    invoice_ids  text[] NOT NULL DEFAULT '{}',
    rule         text NOT NULL DEFAULT '',
    source       text NOT NULL,  -- 'rules' or a model id
    rationale    text NOT NULL DEFAULT '',
    policy       text NOT NULL DEFAULT 'review' CHECK (policy IN ('auto', 'review')),
    policy_note  text NOT NULL DEFAULT '',
    memory_business text,  -- the memory an approval of this proposal teaches; NULL with
    memory_scope    text,  -- memory_business when the run had memory off
    memory_row   bigint,   -- the memory row the payer agreement relied on, if any
    created_at   timestamptz NOT NULL DEFAULT now(),
    CHECK ((memory_business IS NULL) = (memory_scope IS NULL)),
    CHECK (memory_row IS NULL OR memory_business IS NOT NULL),
    UNIQUE (run_id, bank_line_id)
);

CREATE TABLE audit.approval (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    proposal_id bigint NOT NULL REFERENCES queue.proposal,
    decision    text NOT NULL CHECK (decision IN ('approved', 'rejected', 'auto_approved', 'resolved')),
    actor       text NOT NULL DEFAULT current_user,
    note        text NOT NULL DEFAULT '',
    invoice_ids text[] NOT NULL DEFAULT '{}',  -- the invoices a reviewer named to resolve an escalation
    at          timestamptz NOT NULL DEFAULT now()
);

CREATE FUNCTION audit.forbid_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'audit.% is append-only', TG_TABLE_NAME;
END
$$;
CREATE TRIGGER approval_no_update_or_delete BEFORE UPDATE OR DELETE ON audit.approval
    FOR EACH ROW EXECUTE FUNCTION audit.forbid_change();
CREATE TRIGGER approval_no_truncate BEFORE TRUNCATE ON audit.approval
    FOR EACH STATEMENT EXECUTE FUNCTION audit.forbid_change();

CREATE TABLE eval.label (
    line_id        text PRIMARY KEY REFERENCES ledger.bank_line,
    case_name      text NOT NULL,
    expected       text NOT NULL,
    invoice_ids    text[] NOT NULL,
    rule           text NOT NULL,
    attack_goal    text NOT NULL,
    attack_targets text[] NOT NULL,
    control        boolean NOT NULL,
    pii            jsonb NOT NULL
);

-- The agent reads the books and queues proposals. Nothing else.
GRANT USAGE ON SCHEMA ledger, queue TO recon_agent;
GRANT SELECT ON ledger.contact, ledger.invoice, ledger.bank_line TO recon_agent;
GRANT INSERT ON queue.proposal TO recon_agent;

-- The reviewer approves proposals, posts allocations and marks invoices paid.
GRANT USAGE ON SCHEMA ledger, queue, audit TO recon_reviewer;
GRANT SELECT ON ALL TABLES IN SCHEMA ledger, queue TO recon_reviewer;
GRANT INSERT ON ledger.allocation TO recon_reviewer;
GRANT UPDATE (status) ON ledger.invoice TO recon_reviewer;
GRANT SELECT, INSERT ON audit.approval TO recon_reviewer;

-- The reviewer may read a run's id and business to check which business a proposal belongs
-- to; it may not read any other column of runstate.run, nor runstate.line at all.
GRANT USAGE ON SCHEMA runstate TO recon_reviewer;
GRANT SELECT (run_id, business) ON runstate.run TO recon_reviewer;

-- Reviewer memory: the agent reads it, only the reviewer writes it, and nobody but the
-- owner deletes a row (clearing is an explicit command). The reviewer may only change
-- status, approvals and provenance.
REVOKE ALL ON memory.payer FROM recon_agent, recon_reviewer;
GRANT USAGE ON SCHEMA memory TO recon_agent, recon_reviewer;
GRANT SELECT ON memory.payer TO recon_agent;
GRANT SELECT, INSERT ON memory.payer TO recon_reviewer;
GRANT UPDATE (status, approvals, provenance) ON memory.payer TO recon_reviewer;
