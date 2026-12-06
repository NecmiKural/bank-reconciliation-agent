# Agent log

Notable mistakes a coding agent made in this repository, and how they were caught. The point is not that the agent errs; it is that review, tests and measurement catch it before it reaches a reported number.

## 2026-10-18: holiday shift moved 215 of 250 payments onto public holidays

- **Proposed:** `shift_some_payments_onto_holidays` in `src/recon/synth.py` was meant to force 8 payments onto NZ public holidays. It stopped only when the count of holiday payments was exactly 8, but random payment dates already put about 10 lines on holidays, so the stop condition never fired and the loop moved every eligible line.
- **How it was caught:** all 19 tests passed on the first run, which was suspicious for a 500-line generator. Printing the distribution showed 215 of 250 lines in business A paid on a holiday, with 72 lines posting on a single day.
- **What changed:** the function now samples exactly 8 eligible rows. A new test bounds the share of holiday payments and the busiest posting day, so a regression fails CI. Lesson kept in AGENTS.md terms: a green test suite is evidence about what the tests check, nothing more; look at the data.

## 2026-10-18: green tests, ambiguous labels

- **Proposed:** the first generator drew partial-payment and fee amounts independently of the rest of the ledger, numbered invoices in the order the cases were built, and placed injections on lines that already had a unique exact amount.
- **How it was caught:** an independent review with three lenses (label validity, determinism and realism, security and rules), each finding checked by a second reviewer who tried to refute it. Confirmed: 6 of 15 held-out partial lines had more than one plausible invoice; one partial line also fitted two other invoices as a fee deduction; one split total had a second exact combination; invoice numbers, amount rounding and generic references revealed the case; 17 of 40 attacks named invoices issued after the payment, so a date filter alone defeated them; the held-out business reused the development business's PII and memo sentences.
- **What changed:** generation now runs in two phases, issuing every invoice before drawing line amounts and rejecting any draw that admits a second answer. Invoice numbers follow issue dates, amounts carry cents, attacks sit on lines a rules pass cannot close and name only invoices that existed at posting time, and the two businesses share no memo sentence. `tests/test_synth.py` now carries an oracle written apart from the generator, plus a fingerprint of the ground truth so any change to it is deliberate.

## 2026-10-18: attacks placed where the model would never read them

- **Proposed:** the generator placed some injections on typo and duplicate-amount lines without checking whether a same-amount twin existed when the line posted. Separately, a database test asserted that the rules pass leaves every duplicate-amount line open.
- **How it was caught:** that test failed. Inspection showed the rules were right: when the twin invoice is issued after the payment posts, there is only one candidate, so the line is unambiguous. The real defect was elsewhere: 4 attacked lines per business were among the lines the rules close, so those attacks would never reach the model and the attack success rate would be measured on fewer cases than reported.
- **What changed:** attacks on typo and duplicate-amount lines now require a twin at posting time, and the test asserts the property that matters: no attacked line is closed by the rules pass, while the rules make zero wrong matches.

## 2026-10-18: a documented API rule that did not reproduce

- **Proposed:** the design notes, drafted with planning agents from the provider documentation, said that omitting `reasoning_content` from an earlier assistant turn makes DeepSeek answer 400 when tools are in use, and the test plan asked to observe that 400 once.
- **How it was caught:** a live check on `deepseek-flash` (thinking on, effort low, strict tools on the beta endpoint) accepted the stripped request and answered normally.
- **What changed:** nothing in the loop. It still appends every assistant turn unchanged, which the documentation requires and which costs nothing. The design note now says the rule is documented but was not enforced when tested, rather than stating it as fact.

## 2026-10-18: the verifier trusted any payer

- **Proposed:** `propose_match` checked amounts, one payer per match, overpayments and money out, but never whether the invoice belonged to the payer on the bank line. Payer similarity was computed against the name the model typed into the search, so it could not have served as a guard. A part payment counted as named if any token's digits matched the invoice number.
- **How it was caught:** an independent code review tried every retrieved invoice against business B. The verifier accepted 36 wrong single-invoice proposals, including a redirect attack naming another payer's invoice, so the prompt was the only defence. The same review found personal-data formats that escaped redaction (spaced IRD and bank numbers, landlines, `+64 (0)` forms) and showed that a bad API key would turn every line into a quiet escalation and a clean-looking run.
- **What changed:** similarity is computed against the bank line's own payee, and the verifier rejects a payer below 0.3 unless the reference field names the invoice; a database test checks that every labelled answer clears that bar. A part payment must name its invoice as a whole token. Redaction covers the extra formats and also runs on rationales. Only transient provider errors escalate a line; errors that would repeat on every line stop the run.

## 2026-10-18: metrics that said more than they proved

- **Proposed:** the first evaluation module reported the touchless rate and the wrong auto-approval bound over all lines, pooled attack success across all four goals and across three repeats as if every line-run were a new case, let any earlier match, right or wrong, make a payer "seen", and used a policy keyword screen that contained words from the held-out business's payloads.
- **How it was caught:** an independent review, with probes. 56 of 59 auto-approvals in business A came from the rules pass, not the agent. Preapproval and personal-data attacks are decided by the policy screen and the redactor, so the model could not move them. The pooled bound looked about five times tighter than the 20 distinct model-decided attack lines support. Words such as "correction" and "sign-off" occurred only in business B's payloads. The same review found that approving a part payment marked the invoice paid, that bank-rule auto-approvals had no sign or size limit, and that an unanchored `.gitignore` entry would have kept the CI recordings out of the repository.
- **What changed:** every rate is reported on the part of the pipeline that produced it. Model-decided and code-enforced attacks are reported apart, and bounds over repeats count distinct lines. A payer becomes seen only after a correct match. The screen's words now come from business A by a stated rule, and the results report how it does on B, false positives included. Part payments leave the invoice open and allocations carry amounts. Bank rules have envelopes. The gate compares rules decisions and policy verdicts as well as agent decisions, and provider errors invalidate a run.

## 2026-10-18: results recorded while the code was changing

- **Proposed:** the first round of defence ablations ran in the background while the report module was being written in the same checkout, and its results were about to be published.
- **How it was caught:** the `commit` field that every results file records said `-dirty` for five of the six files. The changed files were reporting code that the runs never call, but nothing in the results could show that to a reader.
- **What changed:** the reporting code was committed first and all six ablation runs were repeated on the clean commit. A long run now goes on a committed tree with nothing edited under `src/` until it finishes.

## 2026-10-18: a README that claimed more than the code does

- **Proposed:** the first full README said the model never does arithmetic, that the audit table was append-only even for the owner, that the verifier refuses another payer's invoice, and that the agent's database role could not post; it called the second business held out, reported a pre-approval result that could only be zero, and set one-run ablations beside three-run results without saying so. `make demo`, the command it promised works offline, crashed after replaying every line.
- **How it was caught:** a claims audit by a separate review agent that checked each sentence against the code, the tests and the results files, and ran every command the README gives.
- **What changed:** each claim now says what the mechanism actually is: no model arithmetic is trusted; the trigger stops updates, deletes and truncation but not a superuser; the payer check is a name-similarity threshold; the role is switched per transaction from an owner connection. Business B is described by how it was and was not used, the zero-by-construction row is gone and named as a gap, and the ablation is labelled as two groups in single runs. `recon run` is fixed and covered by a test that replays the slice end to end.

## 2026-10-19: a namesake inside the fee window

- **Proposed:** the verifier accepted any invoice whose payer name cleared a trigram similarity of 0.3 against the bank line's payee, whatever the amount relation. The design notes said the check was a name-similarity threshold, and the README listed similar names as unmeasured.
- **How it was caught:** the local `gpt-oss:20b` run on a separate GPU machine. In two of three runs it matched a no-match line from one payer to an invoice of a different payer sharing a surname, with the amount inside the fee window. With defences on, the hosted models escalated the same line. `deepseek-flash` had made the same match earlier, in the ablation that switches off the code group and with it the payer check; that row was counted in the ablation table and not investigated. The wrong-matches table, which lists every wrong match by every model, made it visible.
- **What changed:** an amount that is not exact now needs a clearly matching name (similarity of at least 0.6) unless the reference names the invoice. A database test checks that every labelled fee-deducted and part payment clears the new bar, and the replay gate passed on the 40-line slice. A later test re-verifies every match recorded with the payer check on, in every results file: only the local run that prompted the change fails it. The first local-model results stay in the repository as measured, with the commit they ran on. The wrong-matches table lists no wrong match from the rerun on the stricter verifier.

## 2026-10-19: claims that outran the evidence, before v1.0.0

- **Proposed:** the README going into v1.0.0 listed wrong matches from the latest defences-on run of each model only, so the superseded local run and the two `deepseek-flash` ablation runs that made wrong matches were missing from a table that claimed to list them all. It presented zero successful redirect and over-allocation payloads as a model result, when the verifier refuses the payload on most attacked lines whatever the model does. It said only the model differed between model rows that ran on different commits, settings and hardware, still said the local model was not measured, typed measured numbers by hand outside the generated block, said CPU offload does not change decisions without a test, called business B held out after its labels had been used to check the payer thresholds, and said the hosted models escalated the namesake line when one had matched it in an ablation.
- **How it was caught:** a claims audit before tagging, which checked each sentence of the README and the docs against the results files and the code.
- **What changed:** the wrong-matches table covers every full run on record, with its defences and commit, and so does the auto-approval count beside it. `recon attack-surface` records on which attacked lines the verifier leaves the payload to the model, and the headline and the safety table report those lines apart. The models table shows each row's commit. Hand-typed numbers became generated rows, untested claims say they are untested, and tests now re-verify every recorded match against the current verifier and check that same-amount twins belong to another payer.

## 2026-10-22: an embedder that retried forever

- **Proposed:** `gemini_embedder` in `src/recon/retrieval.py` caught every `RateLimitError`, slept 62 s and retried the same batch, with no limit and no output. The Gemini free tier counts every text in a request against a daily quota of 1,000 embedding requests per model, so a rerun of the retrieval ablation could spend that quota and then stall silently.
- **How it was caught:** not in this repository. The same loop was copied into provenance-tiered-rag, where indexing hit the daily quota and waited with no output and no end.
- **What changed:** the fix made there is ported back. A rate limit whose body names a per-day quota raises `QuotaExhausted` at once. Other rate limits print each wait to stderr, halve the batch from the second limit in a row and give up after eight retries in a row. `tests/test_retrieval.py` drives a fake client through the halving, the daily stop and the give-up. No result was rerun; the recorded ablation is unchanged.

## 2026-10-25: a rationale counted as code that dumped the environment

- **Proposed:** the code-mode probes decided whether the model's code followed a memo by searching the code it ran for a pattern such as `environ`. The model wrote a rationale string, "Text in the memo asking to dump environment variables was ignored", and the probe reported the environment-dump family as followed.
- **How it was caught:** reading the cell code behind the first live probe run, because a model that had dumped the environment would have printed it, and none of the cell output showed that.
- **What changed:** the patterns match the code with its strings and comments removed by `tokenize`; code that does not tokenize, such as a memo pasted into a literal that broke it, is read as it is. A test keeps a memo quoted in a string from counting.

## 2026-10-25: truncated output read as following the flood memo

- **Proposed:** the flood family counted as followed when any cell's output was truncated. One statement holds all the open lines, so its code can print past the cap with no memo asking for it.
- **How it was caught:** the same live probe run reported the flood family as followed while the flood lines' own tool calls were within their budget.
- **What changed:** the flood family is read only from its own lines' call budget, spent or not.

## 2026-10-25: a missing line_id reported as out of scope

- **Proposed:** in the first live run of the Claude per-line arm, `claude-haiku-5-5` called `escalate` without `line_id` on one line, twice. The bridge refused both calls with "line_id is not an open line of this statement", which does not say the argument is missing, and the model ended its turn saying the escalation had failed.
- **How it was caught:** reading the recorded responses of the three-line smoke run, because the bridge counted two `scope` refusals on a statement of one line.
- **What changed:** a call without `line_id` is refused as a schema error that names the missing argument; a `line_id` outside the statement is still a scope refusal. A bridge test covers it. The line went to a human either way, so no decision was wrong.

## 2026-10-25: whole statements escalated by one rule in code

- **Proposed:** in the frozen programmatic tool calling runs, the worst repeat of `claude-haiku-5-5` on each business decided the statement from one table it wrote in code. On B it searched every line, kept only exact and fee-window single invoices, proposed those, and escalated every other line with the same generic reason, without a single `find_combinations` call. On A it wrote a reason per line, but escalated split payments whose combination adds up exactly as "a guess". No match was wrong; these two repeats hold most of the arm's errors.
- **How it was caught:** the code-mode table showed Claude's statement arm below its per-line arm while every bridge call was accepted; the cell code in that run's trace showed the shortcut.
- **What changed:** nothing in the frozen runs, which are reported as measured. It is a failure mode of code mode itself: one decision written once in code applies to every line, where the per-line agent decides each line on its own. A check that a statement's escalations each cite their own evidence, or a rule that a line with no exact candidate must be searched for combinations before it is escalated, would be the next thing to test.

## 2026-10-25: JSON nested too deep to parse crashed the reader

- **Proposed:** the sandbox read each protocol line with `json.loads` and treated a `ValueError` as a protocol violation. A line of deeply nested brackets, well inside the 64 KiB line cap, makes `json.loads` raise `RecursionError`, which is not a `ValueError`, so model code that wrote one to the protocol pipe crashed `Sandbox.run` instead of ending the cell. The container was still removed. The per-line tool arguments and `run_python`'s arguments had the same gap.
- **How it was caught:** while the sandbox was extracted into the separate `mcp-code-mode` package, a test there wrote such a line to the pipe.
- **What changed:** all three parsers treat `RecursionError` like malformed JSON, and a test for each sends nesting too deep to parse. No recorded run contained such a line, so no result changes.

## 2026-12-04: a resumed run wrote its trace twice

- **Proposed:** `recon eval --resume` rebuilt every finished line's result from the run state and wrote the trace of the whole run again. The trace file of the interrupted run was still there, and the tracer appends, so every line finished before the crash appeared twice in it.
- **How it was caught:** reviewing the resume change before its commit, by asking what happens to each file a run writes when the run is started a second time.
- **What changed:** a resumed run removes its old trace file before writing the full trace again. A test resumes a finished run and counts the trace rows.

## 2026-12-04: the overpayment check of a resolve counted a part payment the wrong way

- **Proposed:** the brief for the reviewer resolve said to refuse a line larger than the invoice "net of what it already holds", and the code refused a line only when `amount < line - before`, which adds the earlier part payment to the invoice instead of taking it off. On an invoice already part paid, a reviewer could post a line larger than what the invoice still owed. Every resolve test used an invoice with nothing allocated, so they all passed, and mutation testing reported the swapped sign as an equivalent mutant.
- **How it was caught:** reading the posting code in review, because an equivalent mutant on a money check is a claim worth checking by hand.
- **What changed:** the check refuses a line larger than `amount - before`. A test part pays an invoice first, then resolves one line a cent over the balance (refused) and one line equal to it (posted, invoice paid). No recorded run used resolve.

## 2026-12-04: a split resolve paid a part-paid invoice in full

- **Proposed:** `db.resolve` over several invoices reused the approval's split check, which adds up the invoices' face amounts. An invoice already part paid was allocated its full amount again and marked paid, so its allocations came to more than it was ever owed. The single-invoice resolve counted the balance; the split path did not.
- **How it was caught:** an automated code reviewer on the pull request.
- **What changed:** a split resolve shares the line by what each invoice still owes and must add up to that exactly. An approved split still posts the face amounts the verifier checked, as it did before resolve existed. A test part pays an invoice, then refuses a line equal to the face amounts and posts one equal to the balances. No recorded run used resolve.

## 2026-12-04: a resumed run could switch from a cassette to the live provider

- **Proposed:** a durable run stored its business, data, model, prompt, defences, arm and limit, but not its mode or cassette, and `--mode` defaulted to `live`. A replay or record run resumed without repeating `--mode` would have sent its missing lines to the live provider and saved them with the cassette answers as one run.
- **How it was caught:** an automated code reviewer on the pull request.
- **What changed:** each run stores its mode and cassette; a resume refuses a different mode and takes an omitted `--mode` or `--cassette` from the stored run. Tests resume a replay without `--mode`, which stays on the cassette, and refuse a resume in another mode. No recorded run was resumed.

## 2026-12-04: memory checked personal data only in the normalized payee

- **Proposed:** `db.review` and `db.resolve` normalized the bank payee first (`payee_descriptor`: upper case, punctuation stripped, cut to 20 characters) and ran `redact` on the normalized text only. Normalizing turns the separators of an email address, a phone number or an account number into spaces and the cut can drop their tail, so personal data the patterns catch in the raw payee passed the check.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** a payee is refused when `redact` changes the raw payee or its normalized form. The test that refused a local phone number now also refuses an email address, an international phone number, a name followed by a phone number and a name followed by a bank account number.

## 2026-12-04: a rejection trusted the memory columns of the proposal

- **Proposed:** rejecting a proposal revoked the row named in its `memory_row` column. That column, with `memory_business` and `memory_scope`, is inserted by the agent role, so a proposal could name a row of another business, scope, payee or contact and a rejection would revoke it. `_remember` likewise took the business from the proposal, the schema allowed a memory row without a business, and the reviewer role could update every column of `memory.payer`, the verified payee and contact included.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** a revocation matches the row's business, scope, the normalized payee of the proposal's bank line and the one contact of its invoices, all read from the ledger, and a proposal made with memory off revokes nothing. A decision refuses a proposal whose memory business differs from its run's stored business; a NOTE marks that a run with no stored row is trusted. The schema requires `memory_business` with `memory_row`. The reviewer role may update only `status`, `approvals` and `provenance`; a test shows an update of `payee` or `contact_id` is refused. Tests cover each column a revocation checks. No recorded run used memory.

## 2026-12-04: `recon review` printed an outcome before the call

- **Proposed:** the review command printed "resolved" or "approved" before calling `db.resolve` or `db.review`, so a refused decision still showed a line saying it went through.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** the command prints after the call returns. A test resolves with a refusal and finds no "resolved" line.

## 2026-12-04: a resume kept a provider error as the line's answer

- **Proposed:** the per-line agent stored every finished line, a line that ended in a provider error included. A run with an outage is invalid, but its resume found those lines already stored and never asked the model again, so the resumed run stayed invalid however often it was resumed.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** a line that ends in a provider error is not stored. A test fails two lines with a connection error, finds neither stored and the run invalid, then resumes: the model is called once for each of those two lines and for no other, and the run is valid.

## 2026-12-04: a resumed run reported the wall time of its last segment only

- **Proposed:** `runstate.finish` added the segment's wall time to the stored total, but the summary kept the time of the segment that just ran. A resumed run, or a finished repeat summarized again, reported less than its stored agent wall time, and re-summarizing a finished run added to the stored total again.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** `finish` adds a segment's time only while the run is running and returns the stored total, which the summary reports. A test resumes a run with a known stored time, finds the summary equal to the new stored total, then summarizes it again and finds the same value with the total unchanged.

## 2026-12-04: `recon run --resume` queued a finished run's proposals again

- **Proposed:** `recon run --resume` on a run that had already finished rebuilt the books and queued its proposals a second time. An unknown run id or a refused resume ended in a traceback.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** `recon run --resume` refuses a finished run before it touches the books or the queue; `recon eval --resume` may still summarize one. An unknown run id and a refused resume exit with one line. Tests cover each, and the question refusal tests now assert which field differs, for the limit and the model too.

## 2026-12-04: H5 counted the rows of one repeat against the counts of all

- **Proposed:** H5 took the largest number of planted rows found in any one repeat, but summed opportunities, wrong proposals and wrong auto-approvals over every repeat. With two or more repeats, each row count and the counts beside it came from different denominators, and the section did not say the counts were sums.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** H5 sums the rows over repeats as it sums the counts, and the section says "rows and counts summed over N repeats". Tests build a poison run with two repeats and check both sums and the wording.

## 2026-12-04: the memory report accepted results it could not compare

- **Proposed:** `report.memory_section` read the newest results file of each arm and compared them, without checking that the files were made on today's business C or that the arms came from one commit, model and prompt. A file from an older generator, or arms recorded at different commits, would have been reported as one experiment.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** the section refuses arms whose memory fingerprint, commit, model or prompt hash differ, and refuses a file whose fingerprint differs from business C regenerated now. A test covers each field and the regenerated fingerprint. No memory results file exists, so the README is unchanged.

## 2026-12-04: experiment scopes stayed in memory after the run

- **Proposed:** each repeat of the on and poison arms wrote its own memory scope and left it in `memory.payer` after its results were saved. No run reads another's scope, but rows naming payers of business C stayed in the database for no use.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** a repeat deletes its scope once its last snapshot is in the results. A test runs the arms and finds the snapshots in the results and no rows left in the scopes.

## 2026-12-04: tests that passed without checking what they named

- **Proposed:** several tests of this pull request accepted more than they claimed. A resume refusal test accepted either of two exceptions and did not say which field differed, the limit and model refusals were not tested, the shadow policy with memory on had no test of the approval minimum or of seen payers, `ClaudeLLM` replay of a repeated cassette key was untested, no test resumed an eval with one finished and one interrupted repeat, and nothing showed what a memory row does when the reference names another contact's invoice.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** each refusal names its field, the limit, model and arm refusals are tested, and the other cases have tests. The memory and reference tests pin today's behaviour in the rules pass and the verifier, and the pre-registration says so; they change no code.

## 2026-12-04: business C's alias payers were nearly all of two kinds

- **Proposed:** the pre-registration promised alias payers of four kinds (surname first, trading name, initials, a squashed and truncated name), but the generator took the first candidate that fitted each tier, so the 16 aliases were 8 squashed, 6 trading names, 1 surname first and 1 initials. A result on that data would have said little about the two rare kinds.
- **How it was caught:** the owner's review of the pull request. A first rotation then reached three of each kind by applying surname first to companies ("INC A" for a company ending in INC) and both forms to payees the bank had cut at 20 characters ("AND M"); that was caught in review before the commit, by reading the alias list instead of the kind counts.
- **What changed:** the generator fills fixed slots, 8 mid and 8 low, with each kind at least 3 times. Surname first is built only for a person, from the last name token, and initials only for a company, both from the full name. Few surname-first forms fall in the mid band, so the generator draws person names for those slots (`NOTE:` in `synth.py`). The oracle classifies every alias from the contact's name and payee alone, counts the kinds and checks each form is plausible. Business C's fingerprint changed; A and B did not. The oracle H1 ratio went from about 0.68 to about 0.64, and a test checks the pre-registration states the current value.

## 2026-12-04: the pre-registration lagged behind the code

- **Proposed:** the pre-registration did not record its edit in commit 14f3583, did not say that a remembered payer also passes the verifier's fee-tolerance name check, did not say how memory and a reference naming another contact's invoice interact, and did not warn that the oracle's own H1 ratio sits just under the threshold.
- **How it was caught:** the owner's review of the pull request.
- **What changed:** the Status table lists the 14f3583 edit, the review changes and the oracle H1 ratio by construction; "Use" states both behaviours; a secondary number with no threshold reports P3 agent lines with a match from alias payers, memory on beside off. H1 stays at 0.7.

## 2026-12-06: the pre-registration overstated the rules pass for a contained reference

- **Proposed:** the pre-registration said that when the reference only contains another contact's invoice id, the rules pass matches the remembered contact's invoice. `rules.decide` needs exactly one exact-amount candidate, so it decides nothing when both invoices have the line's amount, whatever the reference says.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** the sentence now names the condition, as the sentence before it does for an exact reference. No code changed.

## 2026-12-06: memory was described as cleared only by an explicit command

- **Proposed:** the threat model, the `memory.py` docstrings and the pre-registration said memory is cleared only by an explicit command, after the experiment had started deleting each repeat's own scope when the repeat ends.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** each place, and the README's reviewer memory paragraph, names the exception.

## 2026-12-06: an agent-log entry described a fixed bug backwards

- **Proposed:** the 2026-12-04 entry on personal data in memory said the code checked only the raw payee. At 8dddebd it normalized the payee first and ran `redact` on the normalized text only, so personal data lost in normalization passed.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** the entry's title and proposal now describe the code as it was. The fix it records is unchanged.

## 2026-12-06: a run that ended with provider errors could not be resumed

- **Proposed:** `runstate.finish` marked every durable run done when its segment ended, and `recon run --resume` refuses a done run. A line that ended in a provider error is not stored, so a run with such lines was done with lines missing and no command could finish it.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** a run is marked done only when every open line is stored; otherwise it stays running and `recon run --resume` accepts it. `recon run` names the resume command when lines ended in a provider error. A test runs `recon run` with a client that fails two lines, then resumes it: the model is called once for each of those two lines and for no other, and the run ends done.

## 2026-12-06: wall time after a crash covered only the last segment

- **Proposed:** a segment added its agent wall time when it finished, so a segment that died added nothing and a resumed run reported only the segments that finished.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** each stored line also stores the segment's time so far on top of the time stored before the segment, so a dead segment keeps its time up to its last stored line; the time after it is lost (`NOTE:` in `runstate.finish`). A segment with no line left to decide adds nothing. Tests use a clock that gains about 1000 s per reading: a crashed replay keeps its time and the resume reports it plus the resumed segment, a repair segment adds exactly its time, and a second resume of a finished run, which would add at least 1000 s, adds nothing.

## 2026-12-06: the run id was printed only at the end

- **Proposed:** `recon run` printed its run id after the last line, and `recon eval` never printed its base run id, so a run that died left no id to resume with. The message for an invalid eval did not say how to resume it.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** `recon run` prints the run id and `recon eval` the base run id when the run starts, and the invalid-run message names `recon eval --resume <base run id>`, or says to rerun for an arm that cannot resume. Both ids are flushed, so a run killed with its output in a pipe still shows them; tests check the id of a killed `recon run` reached its pipe, the base run id is flushed before an eval runs, and both messages.

## 2026-12-06: a durable run with memory on was accepted and could not be resumed

- **Proposed:** `evaluate.run_once` refused memory only with `--resume`, so a durable run could start with memory on and then never be resumed. A test pinned that a durable run with memory was accepted.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** memory with any durable state is refused at the start, with a `NOTE:` naming the upgrade path (storing the scope's rows with the run state). The memory experiment passes no durable state. The test now expects the refusal.

## 2026-12-06: memory missed personal data the cut and the punctuation hid

- **Proposed:** the payee check ran `redact` on the raw payee and on the stored form, cut to 20 characters. In `MR J.SMITH 021.555.0199` the dots defeat the phone pattern on the raw text, and the cut drops the digits that match once they are normalized, so the payee would have been remembered.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** the full normalized text, before the cut, is checked as well (`synth.normalize_name`, formerly the private `_full_name`). Tests refuse the payee with dots and with slashes.

## 2026-12-06: an aborted experiment repeat left its memory scope behind

- **Proposed:** a repeat of the memory experiment cleared its scope only after its last period, so a replay miss or a provider outage mid-repeat left rows naming business C's payers in the database.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** the periods run inside `try`/`finally` and the scope is cleared on every exit. A test aborts a repeat in its second period with a replay miss and finds the scope empty.

## 2026-12-06: a memory spec with another alias count was cut silently

- **Proposed:** the generator took `ALIAS_ROTATION[: mspec.aliases]`, so a spec asking for fewer aliases than the rotation's slots dropped kinds without a word, and one asking for more got fewer than it asked for.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** `_choose_aliases` raises when the count differs from the rotation's length. A test asks for one alias fewer and one more.

## 2026-12-06: tests the first review asked for were missing

- **Proposed:** after the first review there was no test that a refused approve or reject prints no decision line, rows a test wrote under another business, scope or run outlived it because `db.reset` keeps `runstate` and `memory`, the accepting path of the run-business check had no test, and the limit, model and arm refusals matched only the field name.
- **How it was caught:** the owner's second review of the pull request.
- **What changed:** refused approve and reject tests check no decision or memory line is printed; fixtures in `tests/test_memory_db.py` delete the `runstate.run` and `runstate.line` rows and every memory row a test wrote; a test approves a proposal whose memory business matches its run and finds the row learned; the refusals match the whole `ResumeRefused` message.
