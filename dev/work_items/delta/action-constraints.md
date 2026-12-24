# Action constraints and competition

Rick chose the first three fixes after the 24 December synthetic run. This follows
[focused speech](focused-speech.md). Protecting buildings and creating a shared archive are separate decisions.

## Design before editing

1. InputTriageCompiler.classify already interpreted the refusal in call 933.
   The EarlyTriageAssessment kept no operational limit. Main cognition later
   selected two writes from unrelated workflow events. Extend the accepted
   receipt with typed ActionLimit changes. Rebuild ConversationContext.action_limits
   from visible receipts in pm/memory/conversation.py. Keep speaker, scope,
   restriction, source quote and evidence. Only a later explicit release for
   that limit can lift it. No new store or mutable global state.
2. MainCogLoop.prepare_input captures each relevant conversation. Include
   limits when the self or a worker acts for the user. Give the choice a
   short reminder. After route selection compare proposed effects with the
   limits in workflows/main_cognition/action_limits.py. Refuse blanket bans
   directly. Use a focused relevance check for scoped limits. Keep uncertainty
   on the side of withholding. Do not copy limits into the speech prompt.
   Check for newly accepted restrictions on managed handoff and review the
   final note before its file effect. No inference under the memory lock.
   Existing work already performed cannot be undone.
3. RouteAnswer currently permits unvalidated arguments in direct and nested
   starts. Call 1953 passed a path missing outbox/ and the note worker raised.
   Apply workflow argument contracts during normal validation and retained
   voting. Reuse NoteSpec in the note selector and worker. Retain the filesystem
   boundary and the original instruction. A denied operation cannot count as
   a successful write. Repair model output before dispatch, never replay a write.
4. Route selection produces local decisions before resolving body leases and
   prerequisites. Ticks 862 and 901 sent two and three answers. Resolve the
   recipient once across the eligible public actions in resolve_conflicts,
   before forecasting. Prefer direct and pending requests. Keep distinct
   partners and private work independent. Retain rejected candidates and reasons.
   Do not mark unrelated inputs answered or start a losing combined task silently.
5. Test the actual refusals, later releases, unrelated work, recovery, nested
   arguments, path traversal, tool effects, withheld actions and concurrent
   recipients. Exercise local Qwen and embeddings, SQLite and real workflow
   execution. Use saved Spamuel inputs as regression cases. Keep live evidence
   in .runtime/guard1224. Preserve the overnight run unchanged. Check types,
   the targeted test suite and generated documentation.

Risks include ambiguous references, overbroad limits, a stale action after
restart and delayed secondary replies. Compare the selected action, the
published action and actual effects separately.

## Evidence from 24 December

PM 1.4.2 used the local Qwen endpoint on 8080 and PPLX on 8081. Evidence
is under `.runtime/guard1224/`. All runs used synthetic Spamuel data. The
original solo run remains stopped. No Minecraft blocks changed in these checks.

- **Partner limits.** In three fresh classifications of call 933, Qwen tied
  #12400 to #12263. A first effect review also blocked the unrelated
  Thursday entry. Narrowing the comparison to the protected subject fixed
  that case. In `guard-final2.log` each of the three classifications blocked
  #12446 and #12546 and allowed the independent plank and Thursday actions.
  In `triage-seq1.log`, a quoted permission did not lift either limit. The
  later explicit permission lifted only the relevant limit.
- **Handoff.** A new message still awaiting classification cancelled a queued
  task without starting a worker. That order stayed cancelled after a grant.
  A separate worker read the saved checkpoint. It refused the restricted
  line, verified a different 23-byte note and verified the original 77 bytes
  after permission. The speech reviewer blocked a job-interview callback and
  allowed a gardening question. The same test withheld direct and delegated
  Minecraft work and allowed a stop. See `limits5.log`.
- **Malformed arguments.** In `validation-1953.log` the saved response failed
  path validation. On the original prompt, Qwen again omitted the prefix
  on its first try and corrected the path on its next try. The real kernel
  wrote and verified the 129 expected UTF-8 bytes under the task's outbox.
  The worker still checks the filesystem boundary before writing.
- **One public turn.** The stored dispatches at ticks 862 and 901 produced
  one winner each. Fresh routes and forecasts in `competition-live2.log`
  also released one reply each. Ineligible moves had no forecast. A
  two-question selection kept both targets in `competition-combined.log`.
- **Answer tracking.** The live overlap case in `overlap.log` exposed a
  different error. The writer gave both the sandwich name and ingredients
  but the selected plan omitted #11273 from its answer targets. When an
  approved speech plan cites another eligible request, the cycle now checks
  whether its purpose commits to answering that request now. A replay of
  call 99 added #11273. Neither an ingredients-only answer nor a postponement
  added it (`competition-coverage.log`). Uncertainty leaves it open.
  The kernel kept the raw target #11275, recorded #11273 as a confirmed
  addition and returned both (`competition-coverage-kernel2.log`).
- **Fresh conversation.** The full overlapping-input test passed after two
  deferred drafts. The winning plan named both targets directly. Reopening
  a copy of the saved checkpoint with MemoryStore confirmed that #11276
  and #11278 each resolved to #11388. That one published reply supplied
  both the name and the ingredients. See `overlap2.log`.

## Verification

The focused suite passed 393 tests, including two live Story tests replacing
obsolete kernel doubles. See `scoped.log`. Pdb showed the selected request at
argument validation, the worker's write boundary, pending instructions before
admission and the unresolved exchange at replay. See `validation-pdb.log`,
`limits5.log` and `competition-debug.log`. No interactive IDE was used.

The broader 425-test run still reported four failures and 48 errors,
including subtests. Every failing case matched one reproduced against
5e8b4948 with the same environment. See `focus3.log` and `before.log`.
The four remaining legacy modules exercise context planning, speech review,
speech recovery and assistant dialogue with older contracts, missing shards
or substitutes for concrete services. The broader suite also emits database
and transport resource warnings.

The configured Pyright check passed. Expanding it to every affected Python
file exposed the same 93 existing diagnostics in the two hosts as the old
source. Compare `type4.log` and `type-before.log`. Readability checks found
no new findings on changed lines. The locked environment and dependency
checks passed. The strict documentation build passed and the two changed
HTML pages each resolved all 722 distinct local targets.

## Limits

The model still interprets language. A missed restriction or unclear
reference can affect a decision. A new restriction does not undo a past
write or stop a body task already in progress. Existing receipts without
limit information have no retroactive interpretation. Independent work
with stale authority has to be chosen again.
