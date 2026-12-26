# Changelog

All notable changes to Victor are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- An empty `.git` directory no longer counts as a repository boundary; git opens no repository
  in one. It used to make the directory that held it a project root, hide the database of the
  repository around it, switch off the home-directory boundary, and label instruction files
  there as project files. A `.git` file, and a `.git` directory holding a `HEAD`, count as
  before. A directory that holds a Victor store of its own, or a repository of its own
  (`git init`), stays a project of its own.
- A test that starts a live renderer and never ends it no longer silences the console output of every
  later test on the same parallel worker. The test conftest now restores the live-console registration
  after each test; two tool-service tests failed only in a whole-suite parallel run because of it.
- `tests/unit/framework` runs to the end under `pytest-xdist`, where two defects had stopped it,
  and no CI job runs these tests in parallel: a test whose generated ID changed from one process
  to the next, which makes workers collect different tests and `pytest-xdist` refuse the whole
  directory; and a graph build record that carried a node name which cannot be encoded as UTF-8,
  which killed the worker reporting it together with the tests it had left. The records
  `StateGraph` logs while it is built now escape such a name; every other name reads as before.
  A third test passed only when another test had warmed a cache first; it no longer depends on
  that.

### Documentation

- FEP-0047 records what of it is built. The shipped default checkpointer differs from the
  proposal in storage, compression and checkpoint boundaries; there is no fallback on a
  failed write; and YAML-compiled workflows are not durable by default.

## [0.36.1] - Source candidate, 2026-12-25

A patch release. **Upgrade if you use `victor chat`:** in 0.35.1 and 0.36.0 a chat stops working
from its third complex request on.

### Security

- The demos start model-written code without your environment and only in a `bwrap` sandbox, so
  exported API keys, your files and the network are out of its reach. Where `bwrap` does not
  work, a live run refuses to run that code and ends as `ERROR`. `--allow-unsandboxed-code`
  runs it anyway; it can then read your files, also those that hold keys, and use the network.
  Hidden tests are judged from outside that process, so patching pytest no longer passes them.
- The demos remove the API key from every error text they print or record. A key copied with its
  line break made the HTTP client quote the whole header; the line break is now removed too.

### Added

- Every usage event records where the session came from in `run_source` (`chat`, `demo`,
  `workflow` or `benchmark`), separately from `run_kind`. `VICTOR_RUN_SOURCE` seeds it for a
  whole process. Nothing sets `workflow` yet: a workflow run is recorded as `chat`.

### Changed

- A run records the settings it decides with when it starts. The check that asks the edge model
  whether a task is complete now follows that record: changing the flag during a run affects
  the next run, not the current one (FEP-0052).
- Demo run records have a new format (`schema_version` 2). `runs.jsonl` is always written, one
  line as each run ends, with the commit, start time, transport, model, endpoint, temperature,
  thinking, prompt hash and session ids. `docs/demos` describes the fields.
- `evidence.json` of the demos is now an object about one sweep, with its `sweep_id` and whether
  the sweep finished. An interrupted sweep no longer leaves the older result in place.
- Prompt candidates are rewarded only by an independent check (an oracle, hidden tests or a
  benchmark verifier) of a run that was sent their text. The agent's score for its own turn is
  kept as a diagnostic, and ending a chat no longer rewards a candidate (FEP-0017).
- With prompt optimization on, a chat uses only candidates that a benchmark suite approved.
  It used to try unmeasured ones in a share of sessions. `exploration_enabled` and
  `exploration_epsilon` still load and have no effect.
- A prompt candidate is approved only when it beats the shipped prompt by an exact paired test
  at a one-sided 5% level, shared among the candidates of the suite. The previous rule approved
  more than one useless candidate in ten. A suite without `--include-baseline` approves nothing,
  and `--min-approval-pass-rate` no longer has an effect.
- Approvals made before this release are not trusted, because the rule behind them let useless
  candidates through. Such a candidate is not served until it is measured again.
- A candidate loses its approval when a later suite with a baseline shows it to be worse than
  the shipped prompt by the same test.
- An error, a broken environment, a rate limit or a failed model request is not a verdict on a
  prompt. Such tasks are left out of a comparison, and a win must hold even if the candidate
  had lost all of them. A task whose provider failed used to count as failed tests.
- `--parallel` above 1 is refused for a run bound to a prompt candidate, because its tasks
  share one agent and their records could mix.

### Fixed

- A chat no longer fails from its third complex request on. Victor raised its own turn limit by
  half for each such request (50, 75, 112, …), and a limit above 100 ended the run with a
  validation error before the model was called. The raise no longer adds up, and a limit above
  100, such as `--max-iterations 150` in an interactive chat, now works.
- `victor graph impact --type forward` lists what depends on the target, as documented and as
  the `impact_analysis` tool does. It followed the links the wrong way, so it could report that
  nothing depended on a function in use. **Scripts that relied on the old direction must swap
  `forward` and `backward`.** It also counts every affected symbol instead of stopping at 50,
  and refuses an unknown `--type`. Neither the command nor the tool lists the target itself or
  the module that contains it as a dependent any more.
- When an approved run pauses for a second approval, resuming it again checks that the
  sandbox policy is still the one the run started with, as the first resume already did. If
  the policy changed, nothing runs and Victor asks for a new approval.
- A chat without the optional embedding packages says so once, in plain words, instead of
  warning several times on every turn. It no longer promises to load them later, and the
  internal messages about a missing fulfillment strategy and about short replies moved to
  the debug log.
- Prompt optimization no longer learns from demo sessions unless a caller names that source.
  Excluded sessions no longer push real ones out of the learner's window. Demo sessions logged
  before this release are recognised by the demo harness's reference line, and the runs of
  2026-12-22 that predate that line by the opening of their task. An older demo run whose task
  was worded differently, or that was made without the line at another time, is still used.
- The demos reject wrong answers they used to accept, such as `rm -rf /srv/rollback` as a
  rollback or a wrong majority as consensus, and accept right ones they rejected, such as a
  repaired plan, `47325.0` or `"rule": "2"`. They now judge fields the task asks for instead of
  the wording of the reply; `docs/demos` says what the text is not checked for. The
  plan-and-build task no longer contradicts itself, and tasks now state every rule they are
  judged by. Earlier demo pass rates are not comparable.
- A demo run reports its own calls, tokens and time. Team figures used to include earlier
  runs, and single-agent demos always reported zero.
- A demo that hits a provider outage, a time limit or a harness fault ends as `ERROR` with the
  cause and exit code 3, not as a wrong answer. Controls that judge a reply no longer pass
  when the model never answered.
- A malformed value in a model's reply fails a demo; `"p_value": "$0.33"` counted as a harness
  error. A script that prints without end is stopped at 1 MB instead of filling the memory.
- `python -m examples.demos run --runs -1` is rejected; it used to report that every demo
  passed without running one.
- Whether an uncertain change of conversation stage may ask the edge model is decided when a
  session starts or is resumed. Changing `use_edge_model` during a session no longer affects it.
- `victor benchmark run-prompt-suite` compares the prompts it names. A bound candidate is now
  in every request once and the shipped text of its section is not; before, the shipped text
  was sent and the result was credited to the candidate. Binding works with prompt
  optimization off, and starts no learning. Every candidate is checked before the first arm
  runs, so one that is unknown, or whose section the provider's prompt does not have, costs
  no tokens.
- Evaluation artifacts name only the prompt candidates seen in a request. A bound candidate
  that was not sent is recorded as "bound, not served", the suite verdict is
  `RED_NOT_SERVED`, and nothing is recorded for the candidate. Older artifacts that name a
  candidate only because it was configured are no longer counted as evidence.
- `victor benchmark run-prompt-suite --start-task N` skipped N more tasks for each arm. Every
  arm now runs the same tasks, and arms that ran different ones are not compared
  (`RED_DIFFERENT_TASKS`). A task that timed out during setup no longer reports the prompt and
  metrics of the task before it. A stored candidate whose text was edited is refused.
- The candidate evolved after a benchmark run no longer starts with that run's results. No
  task of the run was sent its text.

### Upgrade notes

- **`victor graph impact` changed direction.** Swap `forward` and `backward` in scripts that relied
  on the old one.
- **Prompt optimization serves less.** With it on, a chat uses only candidates approved by a suite
  run on this release or later, with `--include-baseline`. Until then it uses the shipped prompt.
- **`--parallel` above 1 is refused** when a benchmark run is bound to a prompt candidate.
- **The demos need `bwrap`** (the `bubblewrap` package) for live runs of `single-claim-significance`
  and `single-plan-build-hidden-tests`. Tools that read `evidence.json` must expect an object
  instead of a list.
- The domain packages, `victor-contracts` and `victor-codegraph` are unchanged since 0.36.0.

## [0.36.0] - Source candidate, 2026-12-24

### Security

- Victor no longer depends on `orjson`. Releases 3.10.6 to 3.13.0, and some 3.8 wheels,
  can write past their output buffer when they serialize nested arrays (GHSA-x24x-6cph-g679,
  critical), and no fixed release exists. `victor.core.json_utils` now uses the standard
  library and writes the same compact UTF-8 for ordinary data; see the upgrade notes.
- The CPU-embeddings deployment lock moves `transformers` to 5.25.0 (CVE-2026-145808, high;
  it affects `transformers serve`, which Victor does not run), with the versions of
  `huggingface-hub`, `sentence-transformers` and `tokenizers` it needs.
- The VS Code extension's development tools move `cross-spawn` to 7.1.2, past its command
  injection on Windows (critical), and `parse5` to 8.1.1 (CVE-2026-133245, high).

### Added

- Workflows can run in a fixed order in which every declared parent finishes before a step
  runs: `execution: {all_predecessors: true}` in YAML or `all_predecessors=True` in Python. A
  paused run resumes after later steps are edited, and is refused if the completed ones were
  renamed, added, removed or reordered (FEP-0051).
- Coding plans accept `formation: reflection` for implementation steps: an implementer and a
  read-only reviewer work for up to three rounds, and the step completes only when the
  reviewer accepts the declared criteria.
- `victor chat --lib-mode` connects to the provider directly, whatever gateway the pulled
  profiles name.
- Z.AI profiles can turn thinking off with `disable_thinking: true`.
- Independent evidence boards can check exploration, planning and review
  (`docs/user-guide/evidence-board.md`).
- Twenty runnable, self-checking demos under `examples/demos` cover every domain and team
  formation.
- Replies appear while the model writes them in the terminal app, the Textual app and the
  web chat. A dropped connection replaces the partial text instead of repeating it. Other
  apps ask with `client.stream(message, live_replies=True)` or `"live_replies": true` on
  `POST /chat/wire-stream`, and handle the new `reply_start` and `reply_end` events.
  Replies that a policy has to check still arrive whole. `agentic_loop.live_replies: off`
  turns this off (FEP-0053).
- `victor doctor` reports a `TLS Posture` row. The HTTPS connections Victor negotiates
  itself (a Sandhi gateway over TLS, SSO, web tools) get a hybrid post-quantum key exchange
  only when the interpreter links OpenSSL 3.5 or newer; older builds have no post-quantum
  group. Python exposes neither the groups offered nor the one negotiated, so the row reports
  the library's capability rather than a measured handshake. An older library is information,
  not a warning: it does not change whether `victor doctor` calls the install ready. The
  release Docker image (Ubuntu 24.04, OpenSSL 3.0.13) reports this row.

### Changed

- What the chat loop's turn decision remembers about a run is now one typed, serialisable
  object (`TurnState`): the spin, content-repetition, plateau and search-novelty history.
  A run continued from a saved state decides the same way. The loop behaves as before;
  `SearchNoveltyTracker` now takes its thresholds by keyword only (`config=`). This is
  the first step of the shared-core plan ([FEP-0052](feps/fep-0052-shared-rust-core.md)).
- The turn decision is one pure function, `decide`, over a saved state. Given the remembered
  state, the turn's observation and the thresholds (`TurnConfig`), it returns the next state
  and the decision and changes nothing else. The loop decides as before: 300 decisions
  recorded from the previous implementation are kept as data
  (`tests/fixtures/turn_decision/decisions.json`) and have to be reproduced. The layering
  ratchet keeps the two decision modules free of runtime imports. This is the second step
  of the shared-core plan ([FEP-0052](feps/fep-0052-shared-rust-core.md)).
- What the chat loop itself remembers about a run beyond that is saved in one typed object
  (`LoopState`): the effect, criteria and per-turn auditor gates, the collected criteria and
  the loop's own scores and retry counts. `AgenticLoop.snapshot_loop_state()` returns it and
  `restore_loop_state()` continues from it. Starting a run is a restore of the empty state, so
  a new run and a continued one begin the same way. The loop decides as before. The record keeps file names, shell commands,
  tool errors and the previous answer word for word, so filter it before writing it anywhere.
  A score that JSON cannot carry (NaN or infinity) is refused when a state is saved. This is
  the third step of the shared-core plan ([FEP-0052](feps/fep-0052-shared-rust-core.md)).
- `LoopState` also holds what evaluation adds to a run's state (`run_evidence`): the
  low-confidence retry budget, whether a tool succeeded, the caller's completion marker and
  the entries collected for the caller's criteria. Entries are saved as fingerprints, not as
  text. An entry that looks like a credential, or that JSON cannot carry, is left out and
  counted as withheld; a continued run counts it as missing until a tool reports it again. An
  evaluator that reads the text of entries, as the fulfillment checks do for `found_info` and
  `health_checks`, may judge a continued run differently until then. Only the graph
  executor's state is saved. This is the fourth step of the shared-core plan
  ([FEP-0052](feps/fep-0052-shared-rust-core.md)).
- All three deployment locks pin `sandhi-gateway==0.28.2` (the floor stays `>=0.26.0`). The
  release adds nothing but catalogue entries for Z.AI `glm-5.3-flash` and `glm-5.4`; the
  gateway behaves as in 0.28.1.
- Starting a chat reads only the evaluation results that changed since the last start.
  Building a chat loop calibrated its thresholds from every saved result on each start:
  165 ms with 750 results after ten months, and growing with the history. A small derived
  index now sits beside the results (`.runtime_feedback_answers.json` and
  `.runtime_feedback_payloads.json` in `~/.victor/evaluations`), which brings a start to
  about 5 ms with the same answer. The first start in a folder pays the old cost once and
  writes the index. Both files are safe to delete: they are rebuilt, and never read in
  place of a result.
- Starting a chat no longer loads the OpenAI SDK unless an OpenAI client is built, and ten
  loaders that read shipped YAML at a start use PyYAML's C loader. The SDK takes about a
  quarter of a second to import and was pulled in, while the first agent was built, by the
  provider module that the Sandhi transport builds on. The C loader gives the same data as
  the pure one for every file Victor ships. Nine of the loaders catch their
  own errors and continue with built-in defaults, so each now has a test that reads the
  shipped file and compares it with the pure loader's result. In a fresh
  process the first agent took 1.67 s to build before and 1.25 s after, on an idle machine
  and with a stand-in for the provider; agents after the first were already fast.
- Starting a chat no longer loads the embedding model. Every start built the collection of the
  skill matcher and, with no skill to embed, asked the model for its width, which imports torch
  and loads the weights on the event loop. An empty collection now asks nothing, and remembered
  embeddings are checked against the model only once it is loaded. Where there are skills to
  match, the model loads in a worker thread while the chat starts, and a first message sent
  before that is done waits for the rest. A one-shot chat that embeds nothing went from about
  10 s to 5.3 s and from about 1.2 GB to 225 MB of memory. If a search finds that the
  remembered embeddings do not fit the loaded model, it computes them again, and the zeros that
  stand in for a failed embedding are no longer remembered. Loading the model no longer
  replaces `sys.stderr` for the whole process, which could lose what was written to it while
  the UI was running.

### Deprecated

- `agentic_loop.executor: standard`, the older agentic loop. The next minor release removes
  it, together with its planning gate, paradigm routing and semantic response cache. The
  default loop has never used those three.

### Fixed

- A session no longer logs `Resolved section … from evolved source` when nothing is
  evolved for the tool-effectiveness section. The injector still lists it, as a static
  fallback payload, and the resolver reported that as evolved content.
- Teams keep to their limits. `total_tool_budget`, `max_iterations` and `timeout_seconds` were
  accepted and ignored; they are now enforced, and a team that breaks one fails. Teams also
  honor their declared supervisor, keep a member's stop outcome across plans and workflows, and
  report an error for every failed outcome. A failed generator or critic no longer counts as
  an accepted reflection.
- Plans wait for the consent they ask for before later work starts, keep explicit planner
  controls, and no longer deadlock a chat turn.
- Tools respect the current mode's permissions when they are listed and when they run, also in
  concurrent turns.
- Leaving or stopping a chat ends its running turn before the session is released, in the web
  chat, the API, Chainlit and VS Code. An interrupted remote stream is reported and not run
  again, clients no longer share services or approvals, and a session limit is checked before
  a chat client starts.
- A profile's `max_tokens` applies to clients that do not pass one. It was always 4096.
- A cached tool result is no longer reused for a file with the same relative path in another
  directory.
- A YAML workflow is compiled again when a callback, a referenced file or an environment value
  it uses changes, and not when a file is only touched, which had lost paused threads.
- The domain packages (0.16.1) ship their workflow and tool-dependency YAML files, which were
  missing from the published wheels; without the second, an installed package had no tool
  dependencies. The hierarchical teams of coding, research and data analysis get a tool budget
  that covers the supervisor. All five need `victor-contracts>=0.17.0`, and the coding runtime
  extra needs `victor-ai>=0.32.0`.
- `/prompt-optimize` reflects on how many tokens the sessions used. Traces built from
  `usage.jsonl` always reported zero tokens, so the reflection was told the sessions had used
  nothing. Each completed stream's token count is now added to its session's trace, and a
  session known from both the usage log and the conversation store keeps that count.
- `/prompt-optimize` and `victor benchmark evolve` discarded the rewrite of a short
  section. The rewrite was asked for up to the 1500-character cap, truncated to it, and then
  rejected for growing more than 240 characters over a section shorter than 1260 characters;
  three of the sections GEPA rewrites by default are that short. It is now asked for at most
  240 characters over the section, the most the growth gate keeps. A cap passed explicitly is
  not tightened further.
- `/prompt-optimize` and `victor benchmark evolve` get a rewrite back from a reasoning model.
  The rewrite asked for the new text without a reasoning effort, so a model such as glm-5.3
  ran at its default (max), the reasoning used up the whole output budget, and the reply was
  cut off before its first word; the retry with a larger budget only bought more reasoning.
  The rewrite now asks for a low effort when the model advertises one, and is sent as before
  otherwise. Reflection keeps the model's default. For a Qwen model the intent replaces
  the `/no_think` prefix when the model advertises a low effort, and an intent sent with a
  request takes precedence over a provider built with thinking disabled.
- A run that uses up its iterations, or whose verification keeps failing, is no longer reported
  as a success by the default loop without streaming, and the error says why it stopped.
  Sub-agents, teams and plan steps now count such a run as failed.
- Such a run could also end with a blank reply. It now makes one more model call to answer from
  what its tools found.
- The advice to stop searching no longer replaces the system prompt on Anthropic models. In
  streamed chat it never reached the model.
- The default agentic loop tells the model why its claim to be finished was not accepted, and
  sends the budget and repetition messages. It worked them out before but dropped them.
- Llama 3.2 and Qwen3 on Ollama deliver their replies as written. An example tool call in
  an answer is shown instead of run (FEP-0053).
- `/prompt-optimize` and `victor benchmark evolve` run while `prompt_optimization.enabled` is
  off, which is the default. The switch had also hidden the learner from both on-demand
  commands since #1702, and `/prompt-optimize` then reported that the RL coordinator was not
  initialized.
- A stored prompt candidate keeps its row, id and creation time when the prompt optimizer saves
  it again, and starting the prompt optimizer no longer rewrites candidates whose frontier state
  has not changed. It had re-saved every one with a new id and creation time, which hid when a
  candidate first appeared from `scripts/prompt_candidates.py audit` and kept every candidate
  looking new. Background evolution goes by that age, so with optimization on it runs again;
  see the upgrade notes.
- The Textual app shows answers again. Its event loop starts tasks at once, which left the
  default chat loop's turn waiting for ever (regression from #2141, never released).
- Answers from Anthropic, Bedrock, DeepSeek, Mistral, Moonshot, OpenAI, Qwen, xAI and
  Z.ai arrive as the model wrote them. The old clean-up removed shell commands, JSON
  examples, tags and repeated code blocks from correct answers. Other providers keep it
  until they have been measured. `tools.typed_replies: off` restores it for all
  providers for one minor release (FEP-0053).
- No tool runs from a reply whose tool calls are malformed or cut off. The model is told
  what to send again (FEP-0053).
- `sandhi-gateway` 0.28.0, which the locked 0.28.2 includes, offers the hybrid post-quantum group
  `X25519MLKEM768` first on every provider connection Victor's transport
  negotiates through it; a provider without that group still gets P-384, X25519
  or P-256. It also carries the fix for api.anthropic.com tagging every
  `tool_use` block with `caller: {"type": "direct"}`. Sandhi releases up to 0.27.1
  refuse that block on the typed path with `output_projection_error`, so each
  Anthropic tool-calling turn failed with "output projection refused" (502, not
  retryable). 0.27.2 and later accept the documented default. A transport test
  against the real binding covers the shape.
- Two dependencies that Dependabot does not reach move off their open advisories.
  The CPU-embeddings deployment lock pins `filelock==4.3.0` (was 4.2.1): the 4.2.x
  releases carry 29 advisories (5 medium, 24 low), and that lock feeds the release
  Docker image. The VS Code extension's `minimatch` override moves to 11.0.10 (was
  11.0.5), clearing GHSA-cf2h-pxjq-68xw (high), GHSA-c859-jr93-m5j4 and
  GHSA-hqmv-qgp3-jx75 (medium) and GHSA-3924-r96c-gp9w (low).
- Replies and streams from llama.cpp work through the Sandhi transport. llama-server adds a
  `timings` object to every reply and to the last chunk of every stream, and Sandhi releases
  before 0.28.1 refused the whole reply for that unknown field ("output projection refused").
  A `timings` object that holds anything but numbers is still refused. A transport test against
  the real binding covers the recorded llama-server shapes.
- A run no longer adds to the lists in its caller's context. Entries collected for a criterion were
  added to the caller's own list, so a second run with the same context could complete on what
  the first had found. The collected entries are therefore no longer visible in that list after
  a run; without such a list in the context they never were.

### Upgrade notes

- **Background prompt evolution runs again with `prompt_optimization.enabled: true`** — it
  starts at chat startup once the newest stored candidate, of any section or provider, is seven
  days old, and a run that stores no new row does not postpone the next one. The default
  `false` keeps optimization on-demand.
- **Team limits now stop work.** A team that relied on its limits being ignored can fail. Upgrade
  the domain packages to 0.16.1 together with Victor: the hierarchical teams of 0.16.0 can use up
  their budget before the supervisor's last run.
- **Team limits must be positive.** Any other value raises `ValueError` before a member starts.
- **`--planning` plans every turn.** It used to plan only complex tasks. Leave it out for the
  automatic choice.
- **A `VictorClient` owns its container.** Passing one container to two clients raises
  `ValueError`, and a failed service start is reported instead of continuing without services.
- **An unknown `SessionConfig(mode=...)` raises `ValueError`.**
- **`Agent.create(max_tokens=...)` defaults to `None`**, which means the profile's value, or 4096.
- **`json_utils` accepts fewer dict keys.** Keys that are plain enums, UUIDs or dates, and
  `sort_keys=True` over keys of mixed types, raise `TypeError`; convert the keys to text.
- Victor needs `anyio>=4.4.0`.
- **`needs` and `depends_on` on workflow nodes log a warning.** They never had an effect. The next
  minor release refuses them.

## [0.35.1] - Source candidate, 2026-11-29

### Fixed

- Integration CI wedges (three incidents, all passing on rerun, all silent at the job
  timeout): the per-test timeout cannot reach a between-tests teardown hang, so the
  unbounded `proc.wait()` teardowns identified as the likely perpetrators are now bounded
  with kill+abandon semantics, and the shard is armed with faulthandler dumps and an
  ABRT-before-timeout wrapper — the next wedge produces a stack trace instead of a silent
  cancel (#2052).
- Codegraph 0.16.2: header language classification strips comments and strings in one
  strings-first scan (a `/*` inside a string literal no longer eats the file's signals);
  C++ template specializations of the same primary get distinct structural keys
  (concrete arguments participate; parameter-name references still collapse — the primary
  definition's key is unchanged); the case-insensitive volume probe requires same-inode
  resolution instead of mere swapcase existence (#2053).

### Changed

- Routine dependency maintenance: 21 Python and 8 JavaScript updates (#2034, #2005);
  ADR-0050 edge-timeout documentation (#2055).

### Upgrade notes

- **victor-codegraph 0.16.2 is the hard pin** — publishes to PyPI ahead of this release.
- C++ stable keys change for template specializations — the `victor graph index --force`
  advisory from 0.16.1 covers this window (Rust keys unchanged from 0.16.1).

## [0.35.0] - Source candidate, 2026-11-27

### Added

- C/C++ header indexing with structural C++ identities: headers are classified
  C vs C++ from their text, in-class vs out-of-class definitions cannot collide,
  and the header default is computed from the full discovered inventory every
  run (#2041). The scip-clang compilation database can be named explicitly
  (config or `--compile-commands`) with typed skips for missing/ambiguous/
  outside-root databases (#2042).

### Fixed

- Codegraph grammar port: tree-sitter-language-pack 1.26+ wraps item attributes
  in an `attributes` container child; dual-shape walks support both generations,
  collection is nearest-first so signature prefixes stay byte-identical across
  packs (no cross-pack identity drift), and the module attribute walk is bounded
  at the first non-attribute sibling (an unbounded walk stole `#[path]`/
  `#[cfg_attr]` from preceding items and silently dropped cross-file edges —
  found by the promotion review). Pin lifted to `<1.29`; victor-codegraph
  0.16.1 (#2039, #2040, #2047).
- LiveDisplayRenderer teardown is guaranteed on every exit path: a renderer
  fixture with `finally` + invariant, a context-manager form, and idempotent
  cleanup close the rich-Live xdist worker wedge behind two promotion incidents
  (#2038).
- Colliding symbols are quarantined individually instead of poisoning whole
  files; edges into quarantined symbols are dropped at all three layers with a
  fail-closed backstop (#2045).

### Changed

- black/ruff/mypy pinned in one place at their latest releases, with guard
  tests (#2043).

### Upgrade notes

- Deployment locks move to `sandhi-gateway==0.27.0` (floor stays `>=0.26.0`;
  0.27.0 is the published Latest, validated by the 0.34.1 fresh-install smoke).
- **victor-codegraph 0.16.1 is a hard pin** (`victor-codegraph[treesitter]==0.16.1`);
  it publishes ahead of this release.
- **C++ stable keys changed** — re-index C/C++ projects with
  `victor graph index --force`. Rust keys remain join-compatible across the
  language-pack upgrade.

## [0.34.1] - Source candidate, 2026-11-26

### Fixed

- Subagent stream error terminal: the context-size fallback's inner `except ... as e`
  shadowed the outer handler's binding; Python's implicit `del` then crashed the
  error-chunk construction with `UnboundLocalError` exactly when a stream failure was
  severe enough that `get_messages()` also failed — the parent saw a dead generator
  instead of the graceful error terminal (#2028).
- Planning complexity gate compared enum string values lexicographically
  (`"complex" < "moderate" < "simple"`), inverting the gate: complex tasks did not
  trigger planning at the default threshold while simple ones did. Now compared by
  semantic rank (#2029).
- Produced-artifact list extraction kept prose lead-in lines ("Found the following:")
  as routing items when real items followed; colon-terminated lead-ins are dropped
  (#2029).
- Planning provider overrides (CLI `provider:model` and profile `planning_provider`)
  imported `get_provider` from a module that does not exist, silently swallowed by the
  surrounding handler — the overrides never worked. Both sites now resolve through
  `victor.providers.registry.create_provider_or_none` with a miss-fallback to the
  parent provider (#2030).
- The buffered `execute()` path carried the same shadowed-exception defect #2028 fixed
  in `stream_execute` (found by the release adversarial review, one method over): the
  details dict crashed with `UnboundLocalError` when a chat failure coincided with a
  `get_messages()` failure. Distinct binding + RED-first negative test; the
  planning-complexity rank map also gained an exhaustiveness guard (#2033).
- The codegraph package pins `tree-sitter-language-pack<1.26`: upstream grammar packs
  from 1.26 changed cfg-variant node identity and broke the Rust identity/relations
  contract tests (grammar port tracked as a follow-up) (#2035).

### Changed

- Integration CI shards run with a per-test `--timeout=300`: one hung test costs one
  test, not the 30-minute shard (#2025; the 0.34.0 promotion hit this with a rich-Live
  TUI hang at 99%).
- ADR-036 controlled battery recorded green; field-data enablement hints corrected to
  name the effective CLI switch (#2026, #2027).

## [0.34.0] - Source candidate, 2026-11-25

### Added

- Background subagent mode: `spawn_subagent` accepts `background=true` with
  `subagent_status` / `subagent_result` companion tools and a per-session bounded run
  registry; hallucinated run ids are refused and terminal events notify the session
  (#2018, completing the FOU-A1 arc with foreground subagents).
- `browser_tool`: headless-browser page read for JavaScript-required pages (FOU-A5
  phase 2, #2016), with example surface reconciled to the shipped tools (#2017).
- Sandhi endpoint dialect configuration: `endpoint_profile` and `protocol` are admitted
  on `ProviderConfig`, and a configured `protocol` now reaches the typed transport on
  the direct path (previously it loaded nowhere and was silently dormant). Selecting
  `openai_chat_completions` switches the request dialect to `max_completion_tokens` for
  OpenAI's newer models; the bindings fail closed on an unknown profile (#2019).

### Changed

- The Sandhi consumer contract is now a floor: `pyproject.toml` declares
  `sandhi-gateway>=0.26.0` (the endpoint-profile dialect requires 0.26+), so sandhi
  maintenance/minor releases ride without a Victor edit. Deployment requirement locks
  stay exact (`==0.26.0`), runtime installation errors and docs name the floor, and the
  alignment guards enforce the split — including that no exact pin reappears in
  pyproject and no floor appears in the locks (#2021).

### Fixed

- Graph checkpointing: a completed run is checkpointed at the END boundary so FEP-0032
  completed-thread resume guarantees hold even when the last node's write raced the
  run's completion (#2000).

## [0.33.2] - Source candidate, 2026-11-23

### Fixed

- Preserve explicit profile and account API keys in direct OpenAI and Z.AI mode.
- Warn when a local gateway or endpoint override takes precedence over a pulled Sandhi profile.

## [0.33.1] - Source candidate, 2026-11-23

- Pin the published Sandhi 0.24.1 Python wheel.
- Expose a scoped planning-session API for embedded gateway callers and an
  async exact-value check for model reasoning effort.

## [0.33.0] - Source candidate, 2026-11-22

Prepared package version: **0.33.0**.

### Added

- Add profile-scoped `gateway.ca_file` trust for Sandhi gateway providers. Victor
  validates an absolute path, includes it in capability and typed-handle cache
  identity, forwards it to Sandhi FFI, and uses it for model discovery without
  changing process-global TLS trust. Sandhi enforces hostname and certificate
  verification, redirect refusal, a bounded regular certificate file, and the
  TLS 1.2 minimum.
- Add the opt-in ADR-036 field-data recorder and evidence-table CLI.

### Changed

- Pin `sandhi-gateway==0.24.0` for exact Qwen3.7 Plus and GLM-5.3 thinking
  capability admission and provider-scoped private CA trust, and advance Victor
  AI/Native release metadata to 0.33.0.

### Fixed

- Route every wrap-then-spawn launch through the shared sandbox seam.
- Version the Sandhi metering key with the billing group so independent events
  cannot overwrite one another.

## [0.32.0] - Source candidate, 2026-11-20

Prepared package version: **0.32.0**.

### Changed

- Pin `sandhi-gateway==0.23.0`. Sandhi-backed providers share one portable
  request path and delegate exact model admission, provider-specific request
  encoding, and native cache-marker placement to Sandhi. Victor expresses
  reasoning effort through the version-1 `thinking` control.
- Derive `supports_reasoning_effort(model)` from exact Sandhi model metadata.
  Direct transports use the binding descriptor and gateway transports use the
  key-scoped `/v1/models` page; missing, malformed, offline, or unsupported
  metadata fails closed instead of inferring capability from provider names or
  model prefixes.
- Advance Victor AI and Victor Native release metadata to 0.32.0 for the
  coordinated capability and dependency change.
- Pin local Rust development and every Rust CI/release job to 1.100.0 so the
  coordinated native extension is qualified on the same compiler version.
- Pin Maturin 1.16.0 for local native builds and every CI/release wheel job,
  including the portable CCG qualification matrix, to prevent builder skew.
## [0.31.1] - Maintenance candidate, 2026-11-18

Prepared package version: **0.31.1**.

### Changed

- Align the mandatory Sandhi consumer with published `sandhi-gateway==0.21.0`
  across the project manifest and root, API, and CPU-embeddings deployment locks.
  The official wheel keeps the same generated Python contract, wire schema v1 and
  chat-contract minor 14; Sandhi 0.21 additionally owns exact streaming body-budget
  policy. Runtime installation errors and current architecture references now name
  the aligned pin. A separately operated Sandhi service still requires its own
  deployment and provider acceptance decision.
- Advance Victor AI and Victor Native release metadata to 0.31.1 and carry the
  changes already merged to develop since 0.31.0: doctor air-gap readiness
  (#1933), the ADR-036 graduation-battery test skeleton (#1937), and MCP JSON-RPC
  notification/integer-id session semantics (#1938).

### Fixed

- Correct MCP JSON-RPC notification handling, strict request-ID validation, and
  integer request-ID correlation (including ID `0`); preserve IDs on
  method-not-found and malformed-parameter responses, and reset mutable
  initialization/refusal state in per-session server views.

## [0.31.0] - Published 2026-11-18

Published package version: **0.31.0**.

### Added

- Add durable-by-default graph checkpointing, a SQLite checkpointer adapter, the
  checkpoint protocol boundary, loud discard reporting for checkpointed threads,
  and paused-result surfacing across client surfaces.
- Bring the StateGraph executor to parity for run deadlines, verification gates,
  and streaming execution.
- Add the optional provider setting `stream_body_timeout_secs`. Gateway streaming
  calls can declare one bounded advisory body budget to a Sandhi gateway that
  enforces it; direct-provider and buffered calls remain unchanged, and a client
  can never raise gateway policy. The embedded `sandhi-gateway==0.20.0` pin
  remains wire-compatible; exact-policy preflight is provided by Sandhi 0.21.

### Fixed

- Repair the StateGraph real-chat path: provider routing and LM Studio endpoint
  selection, TurnResult evaluation, the Q&A seam, dict-shaped streaming content,
  tolerant state copying, serialization walkers, and runtime handles left in
  checkpoint state no longer terminate usable runs.
- Require the Q&A shortcut to fire only before tools have run, align the Sandhi
  contract minor with `sandhi-gateway==0.20.0`, and register the qwen3.7-plus
  context window.
- Resolve the chat decision service through the explicit service-container
  capability instead of probing private orchestrator state, keeping the FEP-0031
  private-probe ratchet bounded without raising its cap.

## [0.30.0] - Published 2026-11-16

Published package version: **0.30.0**.

### Changed

- Pin the published `sandhi-gateway==0.20.0` binding across the project manifest
  and root, API, and CPU-embeddings deployment locks. The official Linux wheel,
  native module, immutable Linux proxy archive and extracted release binary are
  digest-qualified; 48 binding/contract tests and 16 real public Agent/tool-loop
  cases pass against the published artifacts. Hierarchical rolling budget windows
  remain owned by Sandhi, and no managed-service upgrade or live provider call is
  claimed here.
- Add the FEP-0046 RL `outcome_category` schema migration (core schema v10).
  Historical rows are deterministically backfilled, task outcomes remain separate
  from learner-internal checks, metrics/export rows preserve outcome provenance,
  and unversioned stores fail closed until migrated.
- Publish structured shell and graph-tool outcomes through the owned RL signal
  channel. Shell failures and graph diagnostics retain typed categories without
  mutating model-visible results, and the signal holder is drained after tool
  emission so metadata cannot leak into an unrelated call.
- Add server-owned scope, reservation, lease, connection, turn, revocation and
  restart-epoch admission to the internal web session store. Exact-scope lookup
  and denial happen before session publication; wire-route ownership changes
  remain separate.
- Make gateway activation explicit. `SANDHI_GATEWAY_URL` no longer activates a
  gateway by itself; nested `${SANDHI_GATEWAY_URL}` references expand recursively,
  missing references fail closed, and partial gateway credentials or mode without a
  URL refuse instead of silently selecting direct-provider dispatch.

### Fixed

- Gate auto-commit, workspace-snapshot and UI `/commit` Git workflows through one
  admitted launch decision per logical operation. Required-unavailable and
  unreadable policies refuse before Git, model or file effects; required+available
  wraps every child operation.
- Make documentation release drift, strict MkDocs construction and built-site
  link/anchor checks deployment prerequisites, and reconcile the public 0.29.2
  delivery state. Local and installed release evidence remain separate gates.
- Replace environment-specific doctor examples with generic, non-revealing
  examples.

## [0.29.2] - Published 2026-11-15

Published package version: **0.29.2**.

### Changed

- Pin the published `sandhi-gateway==0.19.0` binding across the project manifest
  and root, API, and CPU-embeddings deployment locks. The official wheel, native
  module, Linux gateway archive and public artifact verifier are qualified
  separately; live service deployment remains a distinct gate.
- Sandhi 0.19.0 keeps wire schema v1 and chat contract v1 minor 14 while adding
  server-owned model-scoped OIDC budgets. Victor continues to expose logical
  model selection and leaves credentials, hidden backends, model-derived budget
  scopes, warn/block decisions and substitution policy to Sandhi.

### Fixed

- Gate API search-route launches, workspace filesystem-root discovery, temporal
  Git analysis, LSP formatter fallback and merge Git operations behind explicit
  bounded policy checks. The new controls cover allowed routes/roots, repository
  boundaries, formatter selection, merge operations and denial paths without
  granting broad filesystem or Git authority.
- Repair the Python maintenance constraint and deployment-lock set after grouped
  dependency updates. Keep independent Contracts, CodeGraph and vertical package
  versions outside this Victor AI patch release.
- Repair extension development dependencies: restore Glob 14, add exact security
  overrides for Microsoft identity libraries, `follow-redirects`, Minimatch,
  QueryString, SerializeJavaScript and DeepMerge, and regenerate the extension
  locks. These development-only controls do not change Victor runtime packages.

## [0.29.1] - Published 2026-11-14

### Fixed

- Raise the deployment Soupsieve floor to 4.1 across runtime lock files and
  align the patched Victor AI/native package versions at 0.29.1. The selector
  update addresses the recorded high-severity vulnerable paths without changing
  Victor's API.

## [0.29.0] - Published 2026-11-14

### Changed

- URL-only Sandhi gateway configuration selects the local starter without a
  user-provided key. Tokens and renewable OIDC are optional explicit choices;
  malformed supplied credentials and protected-server authentication failures
  remain terminal. The starter uses the Sandhi 0.18 server's fixed shared
  identity and retains its durable budgets, cache policy and accounting.
- Pin the published `sandhi-gateway==0.18.0` for the coordinated optional-auth
  and execution-contract migration. Both direct and gateway Sandhi handles disable
  hidden retries; the logical-call owner decides whether another attempt is
  authorized. Official wheel, native-module, release-binary and integration
  provenance are recorded separately.
- A Sandhi stream ending without a validated finish now raises a terminal
  provider error instead of fabricating a successful final result. Unsupported
  portable output must be refused explicitly. Qualification uses the official PyPI
  0.18.0 wheel; Victor release and live deployment remain separate gates.
  Victor Contracts and CodeGraph keep independent versions.
- Provider invocation deadlines are terminal for retry/fallback decisions once
  an invocation has started. Both primary and fallback deadlines retain an
  unknown dispatch outcome; a timeout cannot authorize replay. Reported transient
  provider rejections still use the logical-call retry policy.

## [0.28.1] - 2026-11-12

### Fixed

- Codex session installs reject oversized inference history before writing a
  rollout. File exports surface context warnings; explicit `--context-file`
  handoffs preserve the original session and report replacement losses. User
  and assistant history events now accompany inference items for native display.
- Framework run results preserve current-run executed tool calls and failed-loop
  verdicts, including recovered presentation. Pending provider calls remain
  separate, malformed success metadata fails closed, and skipped tool records
  do not claim modified/read files or executed shell commands.
- Execution receipts retain the `name` alias used by benchmark/audit consumers,
  including traces captured without tool events.

## [0.28.0] - 2026-11-11

Terminal-UI remediation program (12 PRs) plus caller-budget, agent-loop and
recovery fixes. The Sandhi binding remains pinned to 0.16.2; contracts and
CodeGraph retain their independent release versions.

### Fixed

- **tui**: the shell-first bootstrap never rebound the agent into the slash
  handler, so ~20 commands (`/model`, `/save`, `/resume`, `/cost`, ...) always
  answered "requires an active session" (#1745); `"/ "` input crashed the
  slash worker with an IndexError (#1745).
- **tui**: interrupting a turn blocked on the approval modal left the terminal
  modal-locked until the modal's timeout; the modal now dismisses with the
  cancelled turn and the stream generator closes deterministically (#1748).
- **tui**: the session-cost accumulator moved out of the per-stream-event
  usage bar into the once-per-turn report path, eliminating a dormant
  self-multiplication of the displayed session total; `cache_hit_rate` is a
  fraction 0..1 across all producers and consumers (#1746).
- **slash**: duplicate command-name registrations were silently overwritten by
  alphabetical module discovery — `/status`, `/resume`, `/review` each had a
  dead shadow. Plan commands renamed to `/plan-status` and `/plan-resume`
  (code review keeps `/review`; review mode is `/mode review`); collisions
  now warn and are guard-tested (#1747). A partially populated default registry
  completes lazy discovery on its first read.
- **slash**: `/compact --keep 0` (and negatives) silently compacted nothing or
  the wrong half; values below 1 are rejected (#1749).
- **chat_app**: the native Stop control now cancels the child turn task
  defensively before the session slot clears (#1750).
- **providers**: the TLS trust-failure diagnosis recommends the
  platform-correct CA import command (Linux/macOS/Windows) instead of a
  hardcoded macOS command (#1744).
- **agent**: post-loop recovery calls are counted in the stream's usage
  totals (#1758); hang diagnostics and shutdown telemetry preserved (#1757);
  a single post-loop recovery rule for `chat()` and `stream()` (#1743).
- **runtime**: carry caller-declared budgets and completion criteria through one
  run context and budget ledger. Failed override transactions restore prior
  funding without resetting consumed usage; text-forcing completion calls retain
  the stable tool offer.
- **streaming**: propagate unexpected execution errors instead of presenting
  them as successful completion.
- **session import**: recognize modern Claude Code JSONL transcripts with
  leading mode, permission and file-history bookkeeping records.
- **diagnostics**: repeated SIGUSR1 requests dump all thread stacks without
  terminating Victor. Normal and cancelled shutdown flush buffered usage events.
- **validation**: repository scripts take precedence over unrelated installed
  packages named `scripts`.
- **verification**: accept pytest's valid passed-call/teardown-error reports
  while preserving failed verification and rejecting inflated success counts.
- **CLI dependencies**: require the validated Typer 0.27.3 baseline so Click 8.5
  reports missing arguments instead of passing `None` into command handlers.

### Changed

- **ui**: one process-wide themed console (`victor.ui.console.get_console`)
  replaces 43 bare `Console()` sites, so the capability-detected theme
  tokens actually style command output; a grep guard forbids regressions
  (#1752).
- **ui**: status lines carry structured `Severity` (info/success/warning/
  error) instead of substring sniffing — provider errors render red, not dim
  (#1753).
- **tui**: slash dispatches serialize behind a lock with per-command capture
  consoles, ending shared-buffer output bleeding (#1751); tool-args
  correlation has a single owner in the timeline state machine (#1755).
### Documentation

- Align release preparation, protected-branch promotion and deployment checks
  with the canonical workflow. Distinguish published artifacts, installed
  versions, gateway profiles and live provider acceptance.
- Repair stale provider/configuration and fixture links in the published docs.

## [0.27.1] - 2026-11-10

Maintenance release: a single hotfix on top of 0.27.0.

### Fixed

- **embeddings**: bare installs (`pip install victor-ai` with no extras, and
  the Homebrew formula) could not create an agent — every `victor chat` failed
  with `No module named 'numpy'`. Agent creation builds the IntentClassifier,
  whose `StaticEmbeddingCollection` imported numpy at construction; numpy is
  now imported on first vector math, and the cache loader guards itself. The
  background skill-matcher initialization outcome is consumed, so a bare
  install no longer logs asyncio "Task exception was never retrieved"
  (#1738).

### CI

- **release**: the bare-install smoke now proves agent creation without numpy
  (`Agent.create`), and both smoke heredocs run with `python -I` so the
  installed wheel, not the checkout, is exercised (#1738).

## [0.27.0] - 2026-11-10

### Added

- **FEP-0043**: Caller-declared completion criteria gate — callers can specify
  what "done" looks like (stop-on-close marker, iteration budget) and the
  topology honours it. The caller iteration budget binds over the legacy loop
  default when explicitly declared.
- **config/ui**: Central gateway profiles — Victor profiles pull from the
  gateway's curated catalogue with layered defaults (system → user → project).
- **resume**: `/resume <source>:<uuid>` imports and resumes a session from an
  external agent (claude/codex) in one step.
- **graph_rag**: Public hybrid retrieval with a seeding report; read-only
  graph stores for safe multi-tenant queries. The hybrid keyword leg now
  matches natural-language questions (#1713, #1717).
- **handoff**: `/handoff` command + CLI twin for cross-agent handoff with
  bidirectional session context interop.
- **distribution**: Doctor native-drift check, install sync, GitHub-direct
  channel. `victor-ai[graph]` satisfies its own dependency check and reports
  graph readiness.
- **rl**: Default prompt optimization to on-demand only (no longer eager);
  Qwen3.7-plus 512k context window (#1702).
- **budget**: Structured refusal triad recorded at budget enforcement sites
  (#1730).

### Fixed

- **save**: `/save` no longer degrades already-persisted message rows.
- **agent**: Tool offer stays stable across budget exhaustion (#1703). A tool
  call made against an empty offer executes identically on `chat()` and
  `stream()`; #1703's buffered-only text-only re-dispatch was removed for
  FEP-0007 parity, and the parity harness now runs real tool selection on
  both paths (#1733).
- **session**: Import persistence P0 fix + resume-list/importer repairs.
- **graph**: Logging priority chain applied in `victor index graph index`.
- **precise/graph**: Honest JVM toolchain, verified build root, store
  ownership.
- **native**: Dedup livelock on unclosed fence + native version drift guard.
- **FEP-0043**: Guided termination and completion-tool exemptions for declared
  criteria (#1725); caller budget overrides bind over topology echoes, and
  criteria downgrades are surfaced (#1728).
- **interop**: Exported codex rollouts declare a resumable `model_provider`
  (`openai`), so `codex resume` accepts handed-off sessions (#1729).

### Changed

- **session**: Generated `ConversationStore` session ids use the shorter `s_`
  prefix (was `session_`) (#1702).
- **deps**: sandhi-gateway pinned to 0.16.2 (central gateway profiles support,
  ADR-0015 per-provider upstream budgets with the tracked back-leg settlement
  fix; 0.16.1 was never published).

## [0.26.2] - 2026-11-05

### Fixed

- **indexing**: Add refresh-in-progress guard + minimum spacing to graph watcher (#1697)
- **providers**: Add idle timeout to Sandhi stream to prevent hung processes (#1696)
- **db**: Auto-VACUUM project DB in graph watcher lifecycle + lower WAL autocheckpoint (#1694)
- **compaction**: Streaming boundary checks, lifecycle fallback, profile context window (#1693)
- TUI: `VICTOR_TERMINAL` theme no longer crashes on Textual < 8.0. Detection
  via ``inspect.signature(Theme.__init__)`` picks the ansi-native path on
  Textual 8+ and falls back to the VICTOR_DARK hex palette on older installs
  (e.g. the anaconda env on aiserver1, Textual 7.5.0). The theme name,
  dark-mode flag, and theme-cycle (F6) are unchanged — users on older Textuals
  get a degraded-but-functional dark theme instead of a module-import crash.

### Chore

- Add .qwen/.gitignore for worktree isolation directories (#1695)

## [0.26.0] - 2026-11-04

The never-tagged 0.25.0 train (agent stamina ×5, hardened shell/consensus
semantics, victor-contracts 0.17.0, verticals 0.16.0) was prepared on
2026-10-31 but no release tags were pushed — nothing past v0.24.0 had
shipped — so that content and everything below shipped together as 0.26.0.

### Changed

- Consensus defaults to three rounds across the formation, team preset and voting
  protocol. Longer runs remain an explicit override; 15-round stress coverage is
  retained alongside bounded transcripts and cancellation-safe member ownership.
- Main promotion uses a distinct required promotion result over the complete
  reusable test/build/security battery; fast push or feature checks cannot
  provide its evidence. The matching branch-protection requirement is an
  explicit configuration step.

### Fixed

- Consensus honors member concurrency limits, settles cancellation cleanup before
  returning, preserves round checkpoints, and releases obsolete non-durable history.
- Shell inspection uses shared quote-aware redirection/substitution analysis and
  argument-level command rules; opaque execution and mutating flags require
  execution permission rather than being cached as reads.
- Legacy conversation recovery preserves model, provider, profile, token budgets,
  timestamps and project ownership, retaining canonical defaults for missing values.

### Also in this release (prepared as 0.25.0, 2026-10-31)

Requires `victor-contracts>=0.17.0` (tagged and published first); first-party
verticals 0.16.0 ship alongside (`verticals-v0.16.0`).

### Changed

- **Default agent stamina budgets multiplied ×5** (#1637): tool budgets (BudgetLimits
  100/250/500/1000/2500, session cap 10,000), every `tool_budget` default (agent profiles,
  the task-type registry, `task_tool_config.yaml`, ~160 team-spec entries, SDK task hints),
  and every iteration/turn cap (loop 50, chat 250, exploration up to 5,000, complexity tiers
  50–400 turns, conversation/consensus rounds, planner steps, `recursion_limit` 500,
  `ChatService` 1,000, `WorkflowEngine` 125). Stuck-agent detectors (no-tool turns, nudge,
  blocked, consecutive-tool-calls, continuation prompts) and infra limits (retries, timeouts,
  truncation, concurrency) are deliberately unchanged.
- victor-contracts `ModeConfig`/`ModeDefinition` defaults ×5 with the validation bound widened
  500 → 2500 (SDK 0.17.0).

### Fixed

- The bayesian task-complexity path referenced nonexistent `TaskComplexity.MODERATE` and always
  fell back to the SIMPLE budget tier (#1637).

### Changed

- **Default agent stamina budgets multiplied ×5** ("agents run tirelessly"): tool budgets
  (`BudgetLimits` 20/50/100/200/500 → 100/250/500/1000/2500, session cap 2000 → 10000),
  iteration/turn caps (agentic loop 10 → 50, chat iterations 50 → 250, `AgenticLoop`/
  `UnifiedAgentConfig`/`AgentConfig` defaults, per-complexity `max_turns` tiers 10/20/40/10/60/80
  → 50/100/200/50/300/400, per-task-type `tool_budget`/`max_iterations` registry tables,
  exploration/research iteration caps incl. `task_tool_config.yaml`, continuation turns 10 → 50,
  code-correction iterations 3 → 15, workflow/graph execution and conversational/team/mode
  budget defaults across core, `victor-contracts` and all verticals) for longer autonomous
  runs. Stuck-agent detection thresholds (`turn_policy`, no-tool/blocked/loop-repeat
  detectors, continuation-prompt force-completion guards, consecutive-tool-call runaway
  guard) are intentionally **unchanged** — bigger budgets make them more important.

## [0.24.0] - 2026-10-31

Requires `victor-contracts>=0.16.0` (published first); victor-coding 0.15.0 ships with it
(verticals tag `verticals-v0.15.0`).

### Fixed

- **Default text chunking no longer hangs.** `ChunkingConfig()`'s defaults (overlap 128,
  min-chunk 100) made the text strategy's only loop-exit unreachable, so
  `TextChunkingStrategy()`, the registry path and the markdown/JSON fallbacks spun forever on
  ANY input. Overlap is now validated (`0 <= overlap < chunk_size`) and the loop breaks when
  the window stops advancing; previously-working configs produce byte-identical chunks (#1631).
- **Safety rules can no longer be silently disarmed by enum-path mismatches.** One
  `SafetyLevel` str-Enum across every import path (SDK top level, `safety.framework`, host
  `victor.framework.config`): a rule leveled via the SDK top-level export previously matched
  no branch of the enforcer's identity comparison and was silently ALLOWED (#1632).
- **The safety enforcer is now fail-closed everywhere.** A rule whose `check_fn` raises now
  blocks (`(False, "Safety rule could not be evaluated: ...")`) instead of being allowed by
  the core twin while the SDK twin blocked it; which semantics you got depended on which
  vertical instantiated the enforcer. SDK `SafetyConfig`/`SafetyEnforcer` gain the
  `SafetyRule`-style host bridge so all verticals share one behavior, and levels compare by
  value (#1633). **Behavior change**: a crashing safety predicate now blocks the operation.

### Changed

- victor-coding: `JavaScriptPlugin`/`TypeScriptPlugin` share an `EcmaScriptPluginBase`
  (~330 lines); language plugins declare per-language extractor tables instead of carrying
  nine near-identical name-extractor methods (#1625, #1626). Behavior pinned by goldens +
  1,038-file old-vs-new differential (0 mismatches).
- `victor_contracts.rl` `RLOutcome`/`RLRecommendation` match the runtime classes field for
  field (ISO-8601 `timestamp`, required `quality_score`, `is_baseline=False`) — see the SDK
  changelog (#1631).
- Session-less orchestrators no longer share one capability-config bucket:
  `get_capability_config_scope_key()` always returns a value (per-instance
  `orchestrator:{id}` fallback) where the SDK resolver previously normalized
  `None` to the shared global bucket (#1628). No in-repo consumer pinned the
  shared behavior; isolation is the safer default.
- Loader-built `CapabilityEntry` objects are now identity-equal to the SDK class the
  verticals use; the safety/prompt provider protocol submodules re-export the SDK objects
  (#1630).

### Removed

- Dead protocol forks (−1,345 lines), each proven zero-reference incl. published tags:
  `core/verticals/protocols/service_provider.py`, ten shadowed hook protocols in
  `providers.py`, and `core/verticals/format_adapter.py` (#1629).

(Also in this release: the round-4 dedup batch #1625–#1628 — shared helpers, one SDK↔core
object per name for capabilities/safety/vertical-protocol types.)

## [0.23.0] - 2026-10-31

Requires `victor-contracts>=0.14.0`. Release order: this release is published **before**
victor-contracts 0.15.0 (`sdk-v0.15.0`), so a fresh install always resolves a host that refuses
first-party verticals older than 0.14.0.

### Changed

- First-party verticals older than **0.14.0** are refused before import with an upgrade hint
  (`pip install -U 'victor-<name>>=0.14.0'`) instead of failing later: they call SDK hooks at
  import that victor-contracts 0.15.0 removes (FEP-0042 phase 3). Editable source installs are
  not checked. The `coding`, `research`, `devops` and `verticals` extras now require
  `>=0.14.0`.

### Removed

- `victor.framework.chains` (the versioned chain registry) and
  `victor.framework.multi_agent.persona_provider` / `FrameworkPersonaProvider`, deprecated in
  0.22.0 (FEP-0042 phase 2b). Nothing read them at runtime; use
  `victor.framework.chain_registry` / `victor.framework.persona_registry`, which the host fills
  from each vertical's `get_composed_chains()` / `get_personas()` hook on activation.
- victor-contracts 0.15.0 (released right after this version, FEP-0042 phase 3) removes `chain_runtime`, the
  persona kernel's default-registry path (`register_vertical_personas` now requires
  `provider`), `RegistrationPolicy.provider_getter` / `auto_register` and
  `set/get_default_persona_registry`. Published first-party verticals < 0.14.0 fail at import
  against it; see `victor-contracts/CHANGELOG.md`.

## [0.22.0] - 2026-10-30

Requires `victor-contracts>=0.14.0` (released alongside as `sdk-v0.14.0`); first-party
verticals 0.14.0 are released alongside as `verticals-v0.14.0`.

### Removed

- victor-coding's private embedding fork `victor_coding.codebase.embeddings.{base,
  registry,lancedb_provider,proximadb_provider}` (unreachable: the indexer already used
  the core providers). Import the embedding API from
  `victor_contracts.embeddings_runtime` (or `victor_coding.codebase.embeddings`, which
  re-exports it).
- Dormant `victor.agent.complexity_estimator` / `victor.agent.task_classifier` (and their
  shared `edge_decision_cache` core) together with `ParadigmRouter.route_async()` and its
  `use_enhanced_*` flags: nothing called `route_async()` (the agentic loop routes through
  the synchronous `route()`), and the edge-model hook imported a `decide_sync` that
  `victor.framework.agentic_loop` never defined. Routing behaviour is unchanged.
- Import-time persona registration in victor-coding, victor-devops and victor-research
  (`teams/personas.py`) and victor-dataanalysis's `register_data_analysis_personas()`
  (also dropped from `victor_dataanalysis.teams` exports): every call went through the
  persona kernel's default-registry path, which no host installs, so it registered
  nothing (FEP-0042 Phase 2a). Personas reach the host's flat persona registry through
  the vertical's `get_personas()` hook on activation. The private
  `_register_*_personas(provider)` helpers remain for a host that registers personas
  itself and now require `provider`. Importing a vertical's `teams` package emits no
  `DeprecationWarning`.
- victor-devops's `FrameworkPersonaProvider = PersonaRegistryProtocol` alias in
  `victor_devops.teams.personas`; use `victor_contracts.PersonaRegistryProtocol`.

### Changed

- Duplicated code consolidated (round-3 clone scan; −1,946 net lines of non-test Python):
  one namespaced-registry base for the chain/persona registries, shared OpenAI-compatible
  payload/response/SSE helpers for the Azure, Hugging Face and Vertex providers, a shared
  periodic metrics-reporter base, single-sourced Python native fallbacks (`FitResult`,
  truncation, tiktoken loader), and shared evaluation-feedback helpers (`collect_events`).
- Hugging Face responses now report cached prompt tokens (`cache_read_input_tokens`) like
  Azure.
- Removed the unused `victor/framework/rl/monitoring/cli.py` copy of the `bayesian` CLI.

### Deprecated

- `victor.framework.chains` (the versioned chain registry) and
  `victor.framework.multi_agent.FrameworkPersonaProvider` /
  `victor.framework.multi_agent.persona_provider`: nothing reads them at runtime.
  They emit `DeprecationWarning` and will be removed in a future release, no earlier
  than the one shipping victor-contracts 0.14.0 (backlog F-019). Use
  `victor.framework.chain_registry` / `victor.framework.persona_registry`, which the
  host fills from each vertical's `get_composed_chains()` / `get_personas()` hook.
  The SDK bridges to them are deprecated in victor-contracts 0.13.0.

### Fixed

- `chain:` workflow handlers now resolve chains that verticals deliver on activation
  (previously only factory-registered chains resolved); the most specific key wins.
- devops, research and dataanalysis personas now reach the persona registry (and
  `victor capabilities`) through each vertical's `get_personas()` hook; only coding's did.
- Chain and persona registries: `get_*_registry()` and `X.get_instance()` were two
  different singletons; writes no longer skip the lock while another thread holds
  `batch_update()`; subclasses no longer share their parent's singleton.
- `RustContextFitter` coerces a non-numeric message priority to the default instead of
  raising.
- Opting in to structural codebase indexing (`codebase_structural_indexing_enabled`)
  no longer fails with `KeyError: 'victor_structural_bridge'`: the bridge provider now
  registers in Victor's embedding registry, which the coding indexer resolves from, and
  bridge instances are cached per behaviour-defining config (upstream store, workspace
  root, chunk size/overlap, language overrides).

## [0.21.0] - 2026-10-29

Requires `victor-contracts>=0.12.0` (released alongside as `sdk-v0.12.0`).

### Added

- `victor graph similar --mode structural`: structural clone detection over
  SCIP-normalized AST tokens (exact, template and MinHash near-clone tiers)
  that finds logic duplicated under renamed variables (#1578).
- YAML workflows accept `type: team` nodes (compiled to `TeamStepWorkflow`
  with strict validation); a guard test loads every bundled vertical
  workflow (#1588).

### Changed

- The framework `BaseChunker` (`victor.framework.ingestion`) and the RAG
  vertical's `DocumentChunker` now delegate their text, markdown and code
  strategies to the SDK core `victor_contracts.chunking.TextChunker`; HTML,
  JSON, document-type detection and the public APIs are unchanged (pinned by
  characterization goldens). Both `ChunkingConfig` names are now the SDK
  class, which raises `ValueError` for settings the old loop could not finish
  with (`chunk_size <= 0`, negative `min_chunk_size`, `chunk_overlap` outside
  `[0, chunk_size)` or above `min_chunk_size`). Defaults are unaffected
  (#1596).
- Deduplication round driven by the structural clone scan: shared
  `DecisionSupportMixin` and TOON serializer (#1582), the coding vertical's
  `codebase_analyzer` fork removed (#1583), `BaseEventEmitter` for the five
  observability emitters (#1584), shared text-list/manifest/summary/extension
  helpers (#1585), `AdhocMetricsMixin` for the FEP-0014 collectors (#1586) and
  a template `detect_calls_edges` for the language plugins (#1587). Duplicated
  lines 8,986 → 7,935.

### Fixed

- SCIP: Java scopes preserved and polyglot joins strengthened (#1577);
  failures isolated across automatic compiler index providers (#1579); site
  source files retained (#1580); every registered source extension
  discovered (#1581).
- Scoped SDK agent creation enforced and failed runtimes cleaned up (#1589);
  disabled factory startup settings honored (#1591); session tool scope
  enforced through pipeline dispatch (#1592); strict schema errors retained
  for model correction (#1594); vertical prompt policy propagated through
  live system prompts (#1597).

### CI

- Performance baseline benchmarks run under the PR's test toolchain (#1575)
  and the baseline regression check is real (warn mode) (#1576).

## [0.20.0] - 2026-10-29

Requires `victor-contracts>=0.11.0` (released alongside as `sdk-v0.11.0`).

### Added

- `victor graph similar`: semantic near-duplicate families over the project
  graph, with an exact threshold join and a pair-budget guard against
  unbounded output (#1557, #1560).
- Execution overrides on team members from vertical definitions:
  `provider`, `model`, `temperature`, `reasoning_effort` and
  `formation_role` on the SDK `TeamMemberSpec` (#1571).

### Changed

- Duplicate definitions removed across core, framework and the SDK: core
  re-exports the SDK's mode, tool-selection, stage, CCG-builder, tool-type,
  team-member and PII definitions; shared vertical scaffold, persona and
  ComputeStep kernels (#1554-#1556, #1561, #1564, #1565, #1567, #1571).
- Team members with role `supervisor`, `manager`, `lead` or `coordinator`
  map to PLANNER at runtime, as SDK specs already did (#1571).
- ~3.2k unused imports removed; F401 enforced across source and tests
  (#1562, #1570). The duplication ratchet covers rust/crates,
  victor-contracts and victor-codegraph (#1552).

### Fixed

- Code-executor sandboxes no longer leak: containers are acquired lazily,
  owned by their process, removed on dispose/GC and self-expire after an
  idle TTL; cleanup removes only containers whose owner is dead (#1563).
  Evaluation containers carry the same owner labels (#1569).
- FEP-0041 batch planning is wired into production (#1549).
- `codebase_verify` tool registers again (#1564); RL outcome rows and
  provider resolution for GEPA/LLM-critic (#1565).
- Providers: spec-strict Anthropic request body (#1551), GLM-5.3 reasoning
  effort (#1558), typed stream model and terminal receipts (#1559), explicit
  OpenAI response schema projection (#1568).
- Graph: source-location queries select the innermost node (#1566).
- pytest pinned below 9.2 (pytest-benchmark breakage) (#1553).

## [0.17.0] - 2026-10-24

### Added

- **Hierarchical coupling visualizations**: `victor index graph viz --level
  package|module|class` — deterministic query→mermaid over the project graph
  (Tarjan cycle-island highlight; SVG when mmdc is present) (#1483).
- **Native CCG engine, phases 1-2**: statement extraction (28.2×) and the
  complete CCG — CFG + CDG + DDG edge builders — in one detached, rayon-
  parallel batch call (81.1×; 600 files / 4.33M edges identical) with
  record-for-record differential parity; the Python builders stay as oracle
  and fallback (#1488, #1489). Basis and boundary recorded in the native-
  acceleration-strategy doc (item 7, including the fork-pool negative result
  #1487).
- `--parse-workers` / `search.graph.parse_workers`; the silent 8-core parse
  cap removed; GraphIndexStats carries the Amdahl split (parse/persist/
  harvest busy times) printed and sidecar'd (#1481).
- ADR-033 filed: interactive multi-level UML visualization roadmap (#1492).

### Changed

- **Provider message vocabulary kernel** (`victor.core.provider_messages`):
  Message/StreamChunk/CompletionResponse (the most load-bearing types by
  compiler call-graph) as pure data with zero provider deps; base re-exports
  unchanged (#1484).
- Context assembly extracted from the orchestrator (W3: get_assembled_
  messages et al. → conversation/context_assembly.py; the other three
  planned blocks verified already extracted) (#1485). ProfileConfig → its
  own module (#1486).
- **Write path 2.1×** (persist 580→281s on the full corpus): path
  canonicalization memoized (was once per node + per edge — 5.5M
  Path.resolve() syscalls per rebuild); FTS triggers skip statement rows
  (~97% of upserts, pure FTS garbage); search_symbols no longer silently
  switches engines on punctuation (quoted-phrase FTS retry) (#1491).
- Agent.__init__ validates orchestrators structurally, not by class-name
  string; test doubles renamed semantically (AgentOrchestratorMock) with a
  general collision guard and tracked-debt allowlist (#1492).

### Fixed

- Tier-3 skip taxonomy: marker-absent providers report their reason
  (no-tsconfig / no-cargo-toml / no-compile-database / no-jvm-build /
  no-gemfile / no-go-module), never conflated with dump-failed (#1480,
  #1482).
- Cold-import cycle: agent modules importing through the framework.task
  compat facade cycled when framework.task was the first framework import
  (perf-suite collection order) (#1479 — landed in 0.16.0's promotion).
- `victor index graph impact` prefers non-test definitions and lists
  candidates on ambiguity instead of a bare refusal (#1492).

## [0.16.0] - 2026-10-23

### Added

- ADR-032 tier 3 covers **eight languages** (rev 1.9): new `scip-clang`
  (C/C++), `scip-java` (Java), `scip-ruby` (Ruby) and `scip-go` (Go)
  providers join scip-python / scip-typescript / rust-analyzer. Every
  producer grammar is pinned against a real captured dump; toolchain
  install matrix in the graph-RAG guide. Scala deferred with evidence (no
  verifiable emitter in scip-java 0.13.2 — sbt unsupported, Gradle
  instrumentation is JavaCompile-only).
- Tier 3 is drivable and observable from the CLI (ADR rev 1.8): the graph
  CLI/init/watcher resolve settings through `Settings.from_sources()` (the
  env-only snapshot silently ignored every yaml-configured graph option);
  `victor index graph index` gains `--precise/--no-precise`,
  `--precise-timeout` and `--list-partial`; `precise_index_timeout_seconds`
  is wired end to end; per-provider harvest outcomes and join accounting
  surface in the index summary, `victor index graph stats` and the watch
  manifest.
- FEP-0032: interrupted and crashed workflow runs resume at the right node.
- Canonical code-intelligence section in `docs/architecture.md` plus a
  tier-3 deck diagram (`d13`) for the VICTOR_AGENT_GUIDE presentation.

### Changed

- Layering round 2 (#1453–#1466): layering ratchet live (sanctioned pairs
  200 → 98; concrete upward graph edges 612 → 275), RL coordinator reached
  through a core port, conversation-store port, prompt assembly under
  `agent/prompting`, approval chain and policy engine in the runtime.
- ToolPipeline single-call path split into stages (#1472); teams
  coordinator formation run phased with pure delegate-contract builders
  (#1467/#1468 — Stage C item 30 complete); SSO login moved out of the
  workflow package (#1474); FileEditor unified behind one core
  implementation (#1447); embedding models behind a contracts runtime seam
  (#1449).
- CI: the ~1,320 integration tests no workflow ran now run, with the six
  rotted ones fixed (#1462); unit shards ~95% faster after dropping a
  per-test full `gc.collect()` (#1460); circuit-breaker isolation tests
  aligned with per-endpoint keying (#1471).

### Fixed

- victor-rag wheels now ship the live capabilities package (#1446);
  victor-coding's dead completion package removed (−2,628 lines, #1445);
  embedding revision resolved under transformers 5 (#1473); dead protocol
  tail deleted after victor's self-indexed self-analysis (#1451).
- Dependency maintenance: python (10 updates) and rust (3 updates) groups
  (#1434/#1443).

## [0.15.0] - 2026-10-22

### Added

- ADR-032 tier 3 is polyglot with dump caching (full detail in the 0.14.1
  unreleased block below, now released here): scip-python /
  scip-typescript / rust-analyzer providers with producer-owned grammars
  (python 143,558 compiler REFERENCES edges @ 76.9%, TypeScript 1,701 @
  67.4%, Rust 952 @ 89.2% on this monorepo); artifacts cached under
  `.victor/precise/` (unchanged corpus 642s → 54s; the python artifact is
  ~336 MB on monorepo corpora — no eviction, `rm -rf` busts); honest
  per-language accounting; provider-measured dump timeouts.

### Changed

- ADR-032 tier 3.5 (retrieval-first): graph expansion now ranks edges by
  provenance VALUE (compiler > scope/repository resolver > parser >
  unknown/absent) instead of mere provenance presence; the lazy neighbor
  cap sorts before cutting (store order used to drop high-precision edges
  that arrived late in a batch); the parallel traversal scorer consumes
  precision-ordered edges for tie behavior. The retrieval query cache now
  round-trips per-edge metadata — cache hits previously stripped
  provenance, silently degrading expansion order versus misses (legacy
  entries reconstruct with empty metadata, ranked conservatively).

### Added

- ADR-032 tier-3 dump artifacts now cache on disk (`.victor/precise/`):
  one artifact per provider keyed by tool identity + that language's file
  content hashes — an unchanged corpus reuses the (potentially
  minutes-scale) dump across harvests, and editing one language's files
  re-dumps only that language. Atomic, process-unique writes (a raced
  fixed tmp name once persisted a truncated artifact that parsed as a
  valid EMPTY index — now structurally impossible); a zero-byte artifact
  is never cached; a schema bump or `rm -rf .victor/precise` busts
  everything. Note: the python artifact is ~336 MB on a monorepo-scale
  corpus (no eviction yet — the tier is opt-in). Measured on this
  monorepo: an unchanged-corpus harvest drops 642s → 54s (~12x) with
  identical edge counts across runs.

### Changed

- Dump timeouts are provider-measured defaults (python/pyright 1200s,
  typescript 600s, rust-analyzer 120s) instead of one flat 1200s;
  `precise_index_timeout_seconds = 0` (new default) selects them, a
  positive value overrides uniformly.

- ADR-032 tier-3 harvest accounting is decomposed and honest: documents
  whose file has no codegraph node bucket are out-of-corpus-by-codegraph
  (counted separately, never as join failures, and their definitions no
  longer pollute the reference-evidence pool), and the unjoined metric
  splits into definitions-unjoined / target-unjoined references /
  ownerless (import/module-level) references. Per-language harvest
  outcomes and `GraphIndexStats` carry the decomposition. Corpus gate:
  python/TypeScript/Rust compiler-edge counts byte-identical (143,558 /
  1,701 / 952) — accounting only, no join-predicate change.

### Added

- ADR-032 tier 3 is now polyglot (contract rev 1.5 implemented): precise
  SCIP harvesting runs one provider per language present — scip-python
  (python), scip-typescript (TypeScript/JavaScript), rust-analyzer's
  native `scip` CLI (Rust) — each owning its toolchain detection, dump
  transport, and PRODUCER symbol grammar. Per-language outcomes ride the
  harvest (`per_language`: ok/edges, toolchain-absent, dump-failed,
  no-reader); a language without its toolchain skips honestly and never
  blocks the others. First polyglot corpus numbers (this monorepo):
  TypeScript 1,701 compiler REFERENCES edges at 67.4% join rate; Rust 952
  at 89.2%; python per the rev 1.4 dossier (143,558 at 76.9%).

### Fixed

- The SCIP kind map used values from a different proto revision than the
  vendored schema (3/4/5 vs the real Class=7/Method=26/Function=17/...):
  kind-populating producers (scip-typescript, rust-analyzer) would have
  filtered on garbage. Now pinned by test against the vendored enum.

- ADR-032 tier-3 dumps no longer OOM-crash on large corpora: scip-python
  is a Node process whose pyright pass holds the program in memory, and
  Node's default ~4 GB heap aborts around ~2,200 files (observed on the
  victor monorepo). The harvest subprocess now injects
  `NODE_OPTIONS=--max-old-space-size=16384` when the environment does not
  set `NODE_OPTIONS` itself.

- ADR-032 tier-3 symbol parsing now matches the REAL npm scip-python
  grammar (0.6.x package-qualified descriptors, backticked dotted module
  paths, `#` class members — verified against a live 0.6.6 dump; the
  previously assumed `python <file>\`<path>` backtick form is not what
  the tool emits, so real dumps joined nothing). References to symbols
  defined nowhere in the index (stdlib, site-packages) and
  non-symbol descriptors (parameters, locals, attribute fields, module
  inits) are no longer counted as join failures. First real-contact
  numbers on a victor graph_rag slice: 26 compiler REFERENCES edges, 90%
  join rate (was 0%).

## [0.14.1] - 2026-10-21

### Added

- CI duplication ratchet: a jscpd exact-clone scan over the code formats of
  `victor/`, `verticals/`, and `vscode-victor/src/` (shared scan config in
  `.jscpd.json`) now gates every develop PR — the duplicated-line count may
  not rise past `scripts/ci/duplication_baseline.json` (15,911 lines /
  541 clones at introduction). Deliberate dedup lowers the baseline in the
  same PR via `scripts/ci/duplication_ratchet.py --update-baseline`.

### Fixed

- ADR-032 tier-3 precise-index harvesting produced **zero edges on real
  data** and skipped with a misleading reason. The SCIP protobuf reader now
  uses vendored generated bindings (the toolchain is npm-only; the previously
  probed pip packages do not provide the schema), the occurrence join is
  metadata-based against persisted nodes (unique (file, name) match with
  scip-kind agreement and parent-derived scope chains — the old hash join
  mismatched the persisted key shape on every symbol), occurrence offsets
  read all three scip.proto range encodings, the dump timeout is
  configurable (default 1200s, up from 300s) with timeouts no longer
  mislabeled `toolchain-unavailable`, and ownerless references count as
  unjoined instead of being dropped silently.

## [0.14.0] - 2026-10-21

### Added

- ADR-032 tier 3: opt-in compiler-accurate REFERENCES edges harvested
  from an offline SCIP dump (`enable_precise_index`, default off;
  scip-python detected via path, PATH binary, or module). Harvested
  edges carry `provenance="compiler"` and run last so they dominate
  shared CALLS/INHERITS/IMPLEMENTS keys; absent toolchains degrade with
  one log line. Settings-file graph flags now actually reach every
  construction site (new `graph_flag` read-through; the flat-getattr
  reads previously ignored them).

### Changed

- Graduate ADR-032 tier-2.5 scope binding to default-ON
  (`enable_scope_binding` defaults True everywhere; explicit False opts
  out; victor-codegraph < 0.11.0 degrades via the capability probe).
  Indexing now persists resolved REFERENCES binding edges with resolver
  provenance by default. Evidence: 26.9% vs 21.3% resolution on the
  victor corpus, 12.6% vs 5.7% on proximaDB Rust (2.2x); force rebuild
  required to clear stale edges after an ON-to-OFF flip.

### Fixed

- Tool-calling capability overrides no longer silently reset four
  YAML-configured fields (`thinking_disable_prefix`,
  `exploration_multiplier`, `continuation_patience`,
  `timeout_multiplier`) to defaults when thinking mode or dynamic native
  support is detected — all five override sites now use
  `dataclasses.replace`.
- Gemini text-format parser: a `<ctrl42>`-tagged call no longer parses
  twice (the simple-call pass now skips spans the ctrl42 pass
  consumed), and parse warnings now reach the caller instead of being
  dropped on both empty-result paths — malformed tool-call JSON was
  previously invisible.
- Azure tool-calling adapter no longer normalizes empty warning lists
  to `None` (a latent AttributeError for the callers that append to
  parse-result warnings); warnings are always lists.

### Refactoring

- Deduplication program (jscpd-driven, 13 PRs, ~950 duplicated/dead
  lines removed): shared graph-seed accumulator for the vector-store
  impact/localization pair, one conversation core-table DDL,
  canonical MiddlewareProtocol and RL-runtime re-exports, shared
  benchmark CLI option factories, one gemini ctrl42/simple parse loop,
  and the four hand-rolled native tool-call parse loops unified onto
  `BaseToolCallingAdapter.parse_native_tool_calls` (invalid-name calls
  now kept unconditionally per the OpenAI error-response spec; warning
  text unified to `"{name}: Failed to parse JSON arguments"`).

## [0.13.1] - 2026-10-19

### Fixed

- Fix `FOREIGN KEY constraint failed` on graph node upserts whose emission
  order wrote a child before its parent within one batch: real-world Rust
  files emit impl members before their impl block (proximaDB
  `src/audit/mod.rs` failed to index in isolation), and the indexing
  pipeline's per-file retry cannot recover an ordering defect that lives
  inside the single file batch. `SqliteGraphStore` now clears parent links
  that resolve to neither a batch row nor a persisted node (logged, the node
  counterpart of the dangling-edge guard) and writes node batches
  parents-first, breaking the unorderable parent-cycle case (colliding node
  ids) minimally with one cleared, logged link.

### Added

- Budget-aware compaction: cumulative session prefill volume (real provider
  `prompt_tokens` accumulated per response) crossing
  `max_session_prefill_tokens` (default 400,000; `None` disables) forces
  compaction at the next user-turn boundary regardless of context-window
  utilization. Un-compacted history resend amplification is what burns token
  budgets (measured 2026-10-18: 813k tokens across 24 calls of one turn);
  prefix caching keeps the trigger quiet for cache-stable sessions.

### Changed

- Enforce the KV prefix-stability invariant: within a user turn the
  provider-bound payload is now append-only (byte-extension between
  consecutive calls), so provider prefix caching holds. The session-ledger
  render and the composed turn prefix freeze per user turn; mid-loop failure
  hints append as hidden messages instead of re-rendering sent bytes; the
  tool-result dedup view stubs the newer duplicate instead of rewriting the
  older already-sent message; older-message selection is sticky per turn;
  and background/inline compaction defer to turn boundaries (overflow
  overrides). Observability: `[kv-cache] call=N … extended=… boundary=…`
  per call, `VICTOR_KV_PREFIX_DEBUG=1` for per-message hash chains; the
  invariant is enforced by a hard-assert guard test
  (docs/architecture/kv-prefix-stability.md).
- `max_conversation_history` default 100 → 2000 (single source of truth in
  `victor/config/conversation_settings.py`; was three conflicting defaults).
  A firing history-count trim now logs a sanctioned-boundary line.

## [0.13.0] - release candidate

### Fixed

- Patch the Rust workspace TLS dependency to Rustls 0.23.46 for
  RUSTSEC-2026-0346–0349; this path is used by the edge runtime.
- Preserve failed, paused, cancelled and exhausted outcomes across buffered and
  streaming execution, CLI exits, planning dependencies and response synthesis
  (#1306, #1307, #1336–#1349). Independent plan branches can continue; failed
  prerequisites cannot silently become satisfied.
- Serialize chat replacement, resume and teardown; preserve selected profiles and
  persisted conversation continuity. Ship the shared Victor chat theme and
  packaged workflow graph assets (#1271, #1348, #1350, #1361).
- Keep project instructions in the stable prompt prefix, preserve enabled guidance
  during deduplication, and account for the migrated buffered, streaming, recovery
  and planning model calls (#1353, #1355–#1357). Optional judges, LLM compaction,
  resilience helpers and legacy continuation remain outside that qualification.
  Prompt experiments are measured separately from provider token accounting.
- Settle embedding initialization before publishing model/collection state; retain
  edit undo history and invalidate stale verification reads (#1358–#1360).
- Preserve vector eligibility and exact deletion, settle graph cancellation before
  connection reuse, run scoped atomic schema migrations, and publish WAL-aware
  SQLite backups (#1362–#1366).
- Qualify selected source inventories before force cleanup and bound parser/stream
  ownership (#1367–#1369). Atomic generation publication, cross-store reconciliation
  and cross-process snapshot acceptance remain open; preflight is not a rollback
  guarantee after writes start.
- Preserve bound backend receipts without replay and retain failed member checkpoint
  evidence (#1255, #1258, #1260). Full durable continuation and mixed-team C5
  acceptance remain separate from this release.

### Changed

- Give the refreshed VS Code extension its own 0.5.2 artifact version so it can
  be distinguished from the 0.5.1 VSIX bundled with Victor 0.12.0.

- Prepare the five extracted first-party verticals at suite version 0.13.0;
  their separate publication gate is required for the coding extra update.
- Align the optional ProximaDB SDK extra in core and victor-coding on
  `proximadb>=0.4.1,<0.5`. The native wheel remains a separate optional
  installation; installing it does not replace the managed-server adapter.

- Prepare Victor 0.13.0 with contracts 0.10.0 (Python 3.12+ and packaged typing
  markers) and released `victor-codegraph[treesitter]==0.10.3`. CodeGraph owns the
  shared polyglot parser, ambiguity diagnostics and selected-input contract.
- Require `sandhi-gateway==0.14.0`, published and artifact-verified upstream. It
  retains private-CA support and brings completed Codex tool arguments, bounded
  stream admission and an opt-in allowance calculator; live weighted enforcement
  is not included. The network gateway remains optional.
- Textual is an explicit `tui` extra. Keep the core installation independent of
  optional UI/embedding accelerators; qualify each installed deployment shape.

### Deprecated
- **`FrameworkShim` compatibility surface**, **`TeamNode*` workflow
  compatibility aliases**, and the **`WorkflowGraph` alias from
  `victor.workflows.graph`** remain warning-backed shims — full
  deprecation inventory (replacement paths and target removal dates) in
  the 0.7.0 entries below.

## [0.12.0] - 2026-10-04

- Publish Linux x86_64 standalone binaries with per-artifact smoke tests, portable
  Windows secure paths, and frozen-binary dynamic import fixes (#1231, #1233, #1234).
- Make NumPy optional for the core runtime and add a clean bare-install artifact
  gate (#1224, #1225, #1227, #1230, #1238, #1239).
- Recommend `uv` for isolated CLI installation (#1226). Historical 0.12.0 package
  metadata pins Sandhi 0.10.1; the tap's later documented 0.11.0 private-CA override
  does not rewrite that published metadata.

## [0.11.0] - 2026-10-02

### Added

- Add FEP-0037: `POST /v1/classify` on `victor serve` — one structured
  completion with a pinned contract, bearer auth and per-request
  provider/model/endpoint overrides; additive request fields, explicit
  default-provider fallback and 422-vs-502 triage for policy vs
  infrastructure failures (#1196, #1197, #1213).
- Preserve interrupted tool batch evidence and block unsafe resume; batch
  publication requires complete evidence to fail closed (#1208).
- Add the `ProviderPolicyError` class so policy denials surface distinctly
  from connection and timeout failures.

### Changed

- Route chat planning, task guidance, and tool selection through explicit
  runtime capabilities; route streaming governance, completion, tool-call
  processing, conversation history/accounting, and outcome feedback through
  the enumerated runtime view; and move setup, reporting, and teardown into the
  service-owned chat turn frame.
- Preserve configured request/response governance during runtime bootstrap and
  reject invalid configured-gate results instead of treating them as disabled.
- Preserve gateway identity and terminal policy decisions across the streaming
  path; harden the sandhi transport's TLS trust diagnosis and classify TLS
  trust failures distinctly (#1203, #1205).
- Adopt the Sandhi 0.10.1 accounting contract (`sandhi-gateway`
  0.7.0 → 0.10.1) across the proxy and all requirement files (#1206).
- Withhold denied tool results without replay so denied calls cannot be
  re-executed by a resumed turn (#1204).
- Haskell language plugin: emit the class-declaration query spelling that the
  installed grammar era supports (the upstream `type_synomym` rename) so
  query compilation holds across grammar wheels.

### Fixed

- Finalize buffered task reports on cancellation before turn teardown releases
  the shared chat lock.
- Close nested streaming generators before releasing per-turn locks, metrics,
  and task reports so early client disconnects and cancellations cannot leak
  one turn's state into the next.
- Restore the defensive orchestrator probe in the streaming gateway
  rate-limit check — the direct-access form broke every rate-limit retry
  harness — and ratchet the streaming boundary registry to the reviewed
  counts (probes 14, attributes 56) with the justification recorded
  in-registry (#1215, #1211).

## [0.10.0] - 2026-09-25

- Require Python 3.12+ across core, contracts, codegraph, native extensions and
  verticals. CI tests 3.12/3.13; Python 3.10/3.11 installations must upgrade
  before installing the next release. Previously published releases are unchanged.
- Headless and benchmark turns now use the shared per-turn tool-selection
  runtime (FEP-0034 Stage C), including capability/Q&A gates, intent projection,
  and KV policy. Curated schemas remain stable, pruning remains opt-in, and
  supply traces also cover curated early returns.
- Benchmark traces identify the tool-supply cutover with
  `completion_signals.tool_supply_pipeline=fep-0034-stage-c`.
- Pin the development interpreter to Python 3.12 via `.python-version`.

### Added

- Add opt-in `victor review` and framework review panels with strict required-reviewer
  verdicts, no reviewer tools, bounded input and commit-bound PR provenance. Results
  are advisory; they do not authorize merges or prove model-review accuracy.

- Add 77 code-search tests covering filters, cache invalidation, index integrity
  and recovery, literal retrieval, and semantic dispatch/fallback without model
  downloads or a live vector database.
### Fixed

- Permit the exact Dependabot co-author trailer in the attribution gate while
  retaining checks for altered identities, appended text and other bot trailers.

- Preserve full-path CLI suggestions with Typer's vendored Click runtime and
  keep unrelated usage errors on their native exception path.
- Resolve tool-pruning settings at each policy call and isolate team goals in
  per-execution context so concurrent and hierarchical runs cannot overwrite
  one another's assignments.

The historical `v0.10.0` release was published on 2026-09-26; its artifacts remain unchanged.

### Added

- Add the demand-loaded `gh` tool for GitHub pull requests, issues, workflow
  runs, releases, repository queries and API calls.
- Add `victor mcp add` to verify and register project or user-level stdio MCP
  servers with restricted configuration permissions.

### Changed

- Make InferFlux with `qwen3-coder-30b` the default provider while retaining
  Ollama through the `local` profile and stock llama-server through
  `local-llamacpp`. This is the release's primary breaking default change.
- Advance `sandhi-gateway` to 0.7.0 and recognize chat-contract minor 8,
  preserving reasoning-accounting semantics through the current consumer API.
- Complete FEP-0034 tool-supply consolidation: demand hydration, stable tool
  definitions, member-scoped sessions and per-turn supply traces now align
  served chat, headless and benchmark execution.
- Mount the TUI before background session initialization, keep its prompt live
  during turns with a FIFO queue, and make terminal-native mouse selection the
  default.
- Move the supported extension toolchain to Node 24, TypeScript 6, ESLint 10,
  Vitest 5 and Vite 8. Required CI validates the extension only when relevant
  paths change and reuses the existing aggregate runner job.
- Regenerate the core, API and CPU-embedding deployment locks under shared
  constraints and enforce every lock against project metadata in required CI.
- Require Python 3.12+ for this release candidate and run the primary Python CI
  matrix on 3.12 and 3.13; Python 3.11 wheels are not part of this candidate.
- Raise the default bash command timeout from 60 seconds to 120 seconds and
  route GitHub operations through the dedicated `gh` tool rather than `git pr`.
- Retain existing Victor AI compatibility shims through this release and move
  their announced removal target to 0.11.0. Victor Contracts remains on its
  independent version train and keeps its existing stability schedule.

### Fixed

- Preserve Sandhi's reasoning-inclusion convention and per-call folding through
  provider responses, streaming metrics and session pricing while retaining raw
  completion counts, totals and timing provenance.
- Respect explicit curated tool sets before pruning and demand hydration;
  unavailable curated tools no longer expand to the full registry.
- Isolate concurrent team-member sessions, preserve member goals, and restore
  caller context across streaming yields, early termination and timeout cleanup.
- Bound coding-sandbox startup when Docker is unavailable, remove hardcoded
  provider lookups, and initialize the optional skill matcher outside the
  startup critical path.
- Terminate and reap owned MCP stdio process groups across normal close,
  timeout, cancellation and failed initialization.
- Report `edit(commit=False)` as unapplied instead of returning a misleading
  success result.

## [0.9.5] - 2026-09-18

### Fixed

- Preserve Sandhi's boolean reasoning-inclusion convention through response and
  stream models; fold separate reasoning into billable output once per call before
  aggregation and session pricing.
- Retain raw completion counts alongside billable completion counts, preserve
  reported totals, and include separate reasoning when deriving missing totals.
- Preserve independent origin/boundary timing provenance through transport and
  canonical metrics; reject invalid timing values and stale provenance.

### Changed

- Pin `sandhi-gateway==0.7.0` in package metadata and deployment snapshots and
  recognize chat contract minor 8.
- Keep this release focused on the consumer-accounting correction. The broader
  0.10.0 develop features remain outside the v0.9.5 artifacts.

## [0.9.4] - 2026-09-16

### Security

- Fail closed when approval, safety, sandbox startup or verification setup fails.
  Apply temporary runtime budgets transactionally and reject session reuse if
  restoration fails; preserve inherited tool restrictions.
- Keep SDK vertical validation active under optimized Python, and use SHA-256
  for undo integrity checks while validating legacy histories against their text.

- Bind table-description parameters, quote generated SQLite identifiers, and
  validate update columns, metric groups and learner prefixes before SQL execution.
- Restrict debug/workflow text conditions to bounded plain-data expressions and
  reject coverage XML entities and oversized reports.
- Confine Composer edits to workspace paths, allowlist Git context commands and
  pass terminal working directories through the editor API.
- Launch the VS Code backend with separate executable/argument values, without
  shell interpolation. Render temporary D2 diagrams inside a private directory.
- Replace diskcache and persisted Python-object caches with versioned data-only
  storage. Legacy files are rebuilt rather than deserialized; malformed snapshots
  are rejected before replacing live state.
- Update vulnerable JavaScript and Rust dependencies, patched Python build floors
  and CPU embedding constraints. Remove unused GitPython and Python codecov
  dependencies, and omit pip from runtime containers.
- Calculate real CVSS base scores, retain unknown ratings, follow all OSV pages,
  and reject incomplete advisory/manifest results. Query caches now include exact
  package versions; legacy or malformed offline coverage cannot clear a scan.
- Reject unsupported MCP isolation policies before launch, and abort child exec
  if resource limits or root user demotion fail. Use an external sandbox/container
  for filesystem, network, namespace or seccomp restrictions.
- Match complete OS package versions in Trivy inventories, including release
  and epoch fields, so valid image reports retain their actual blocking findings.
- Preserve complete scan coverage for separately resolved core, API and CPU
  embedding deployments. Unaccepted container high/critical findings still block
  publication. Move runtime images to patched Ubuntu 24.04 packages; lower-severity
  unfixed OS findings remain visible in complete image reports.

### Changed

- Replace the workstation requirements freeze with manifest-derived deployment
  snapshots, remove unused vertical NumPy requirements, and keep RAG storage
  exports lazy during package discovery.
- Consolidate containers into core, MCP, native and full targets with installed
  wheels and separate dependency/build stages. Correct obsolete build paths and
  remove unsupported MCP environment-variable examples.
- Update security/dependency documentation and trim development artifacts from
  the VSIX. The Svelte webview uses the supported mount entrypoint.

### Fixed

- Validate generated SQL backup identifiers and preserve bound candidate values.
- Give the coding native wheel its own package metadata so installing it cannot
  replace the Python coding package.
- Report the installed package version from HTTP and GraphQL health metadata.

Victor AI 0.9.4 was published on 2026-09-16 with Python packages,
native wheels, standalone binaries, checksums, SBOM, Docker image and a GitHub
Release. `victor-contracts` 0.9.2 followed on 2026-09-17. See the
[security batch record](docs/development/security-remediation-0.9.4.md) for the
validated deployment shapes and retained historical-risk evidence.

## [0.9.3] - 2026-09-10

### Security

- Raise the GitPython runtime minimum and requirements pin to 3.1.59 to address
  CVE-2026-78676, which failed the blocking dependency scan on develop (#1050).

### Changed

- Bind chat task requirements to the existing session state owner through
  `ChatRuntimeServices.session`, preserving live state across resets and restores
  (#1049).
- Route streaming chunk generation, sanitization, terminal recovery and garbage
  detection through `ChatRuntimeServices.delivery`, using the existing components
  and preserving chunk metadata, error propagation and policy ordering (#1051).
- Lower chat-runtime boundary ratchets and guard against reintroducing direct
  chunk-generator or sanitizer lookups. These are partial FEP-0031 phase-1 slices;
  turn-frame ownership and the remaining Stage C work are still pending.

Public agent APIs are unchanged. `victor-contracts` remains 0.9.1 and
`victor-native` remains 0.8.0 on their independent release trains.

### Fixed

- Drain subprocess pipes before reaping after output caps, timeouts, cancellation
  or callback errors, preventing full pipe buffers from hanging tool execution.
  Execution timeouts also cover commands that close their output pipes early.

## [0.9.2] - 2026-09-08

### Changed

- Consolidated definition-based workflow execution and streaming onto the single
  `CompiledGraph` engine (ADR-030, #1041–#1043). `WorkflowExecutor` and
  `CompiledWorkflowExecutor` remain import aliases for `StateGraphWorkflowExecutor`.
- Consolidated documentation, replaced stale API examples, refreshed architecture
  diagrams, and validated the GitHub Pages build with the pinned MkDocs toolchain
  and an advisory local link/anchor checker. FEP-0031/0032/0033 diagrams describe
  future ownership and resume changes, not completed implementations.
- Made native/Python parity part of the required CI Success aggregate (#1038).
  `victor-contracts` stays 0.9.1 and `victor-native` stays 0.8.0 on independent
  release trains; this release does not change their source or dependency pins.

### Fixed

- Preserved workflow final state, per-node diagnostics and tool counts across the
  adapter, API and YAML paths. Node and parallel failures now propagate correctly;
  condition routing, compute results and parallel child accounting are aligned.
- Closing or cancelling a workflow stream now cancels and awaits its downstream
  execution. Concurrent runs keep lifecycle observations separate, and configured
  workflow timeouts and checkpointers reach the canonical engine.
- Moved SQLite query-result materialization onto the dedicated store worker (#1039)
  and routed integration agent creation through the framework boundary (#1040).

### Migration notes

This patch includes removals and behavior changes for legacy workflow callers.

- Execute a loaded `WorkflowDefinition` with
  `execute(definition, initial_context=...)`. Executor-only `execute_by_name`,
  cache-stat methods and private BFS helpers are removed. Standalone workflow
  definition/cache infrastructure remains available.
- Legacy executor `cache`/`cache_config`, workflow
  `metadata["continue_on_failure"] = True`, and definition execution with a legacy
  checkpoint ID now fail explicitly. Use a graph checkpointer and `thread_id`;
  old BFS checkpoint payloads are not silently migrated. Handle recoverable
  errors explicitly inside nodes.
- Failed graph streams raise after any earlier successful updates. Handle the
  terminal exception and close the iterator when stopping consumption early.
- Ordinary multi-successor DAGs use breadth-first traversal with shared-descendant
  deduplication and a persisted pending frontier. Combining ordinary fan-out with
  cycles or dynamic `Send` is unsupported. Node-based replay and explicit start-node
  overrides reject sequential-frontier checkpoints; ordinary invocation resumes
  them. Existing single-path cycles and `Send` graphs retain their semantics.
- The deprecated `StreamingChatExecutor.run()` alias and unused
  `AgenticLoop.stream_chat()` wrapper are removed. The canonical chat stream is
  `ServiceStreamingRuntime` → `run_unified()` → `AgenticLoop.run_streaming()`.
- The presence of pause metadata does not implement FEP-0032's general
  interrupt-after/resume contract. Chat runtime inversion, graph resume redesign,
  RL relocation and the remaining Stage C work are outside this release.

## [0.9.1] - 2026-09-07

### Changed

- Published the co-design Waves 1–2 and Wave 3 Stage A implementation, including
  boundary guards, runtime and storage fixes, exact native token counting, and
  removal of unused modules. Stage B added the subsequent execution designs.
- The [Victor AI 0.9.1 release](https://github.com/anvai-labs/victor/releases/tag/v0.9.1)
  published on 2026-09-07. Contracts 0.9.1 followed independently via `sdk-v0.9.1`.
  Post-release #1038–#1043 workflow, integration and CI changes belong to 0.9.2.

## [Rust crates 0.8.0] - 2026-08-21

### Added
- First crates.io release of the modular Rust runtime: `victor-protocol`, `victor-state`,
  `victor-tools`, and the standalone `victor-edge` runtime and binary.
- Independent `rust-vX.Y.Z` release tags with ordered, idempotent crates.io publication.
- Public-registry verification through a clean `cargo install victor-edge` smoke test.

### Security
- Removed the native-tls/OpenSSL dependency chain from `victor-edge` and upgraded PyO3, LRU,
  and rustls-webpki to non-vulnerable releases before publication.

## [0.9.0] - 2026-08-16

### Changed
- **Dependency-chain bump (release train)**: `sandhi-gateway==0.1.6` (was
  `0.1.5`) and `proximadb>=0.3,<0.4` (was `>=0.2,<0.3`) across victor-ai and the
  victor-coding vertical; the `requirements.txt` proximaDB source pin advances
  from a floating SHA to the released `v0.3.0` tag. Completes the
  sandhi 0.1.6 → proximaDB 0.3.0 → victor 0.9.0 dependency-chain releases
  (proximaDB 0.3.0 brings pgwire vector search, DuckDB OLAP routing, DV-aware
  SST compaction, relational ABAC; the SDK relaxes collection-name validation
  and defaults ADR-044 canonical oids on).

### Added
- **Effect-grounded completion gate (ADR-010 / EVR-4, opt-in)**: COMPLETE is now
  conditional on a verifiable effect — a workspace delta or verified check
  recorded in the session's tool results, or (for Q&A/no-mutation tasks) a
  grounded claim. An ungrounded COMPLETE downgrades to RETRY (reason
  `completion-without-effect`; bounded by `max_downgrades=2`, then
  annotate-and-allow). New `victor/framework/effect_gate.py` wraps the single
  EVALUATE seam so the gate preconditions every completion strategy. Enable via
  `AgentSettings.effect_gated_completion` or `VICTOR_EFFECT_GATED_COMPLETION`
  (default off per the flag-graduation policy; strict no-op when disabled).
  Measurement: `TrajectoryDimension.EFFECT_GROUNDING` + `EffectGroundingScorer`
  (excluded from `default_scorers()` to keep battery aggregates stable).

### Removed
- **FEP-0015 Phase 2 — deprecation shim removed**: the `__getattr__` shim in
  `victor/framework/step_handlers.py` that kept the unexported `ExtensionHandler`
  and `CapabilityConfigStepHandler` names importable with a `DeprecationWarning`
  is gone; the one-minor-release deprecation window after Phase 1 has elapsed.
  `from victor.framework.step_handlers import ExtensionHandler` now raises
  `ImportError` — depend on the public `StepHandlerRegistry` /
  `ExtensionsStepHandler` surface instead.

## [0.7.5] - 2026-07-12

Maintenance + capability release: completes the Graph-RAG cross-language import
resolver set, wires two latent-but-inert subsystems, and removes a large body of
verified-dead code found by the F-016 call-graph audit.

### Added
- **Graph-RAG import resolution — full language set**: JS/TS (#485), C/C++
  `#include` (#491), and Java/Scala (#496) resolvers, plus Rust `use` resolution
  and Martin-coupling computed from `IMPORTS` edges (#481). Eager provider
  warm-up on graph build (#485).

### Changed
- **FEP-0016 implemented**: `InitializationPhaseManager` now drives all 9
  orchestrator `_initialize_*` phases via `run_phase`; a guard test prevents a
  phase being silently lost (F-002, #477/#478).
- **Credit-assignment feedback loop wired** (F-016f): `assign_turn_credit` now
  fires at the universal per-turn teardown, so the online tool-guidance loop
  actually runs when credit tracking is enabled (#505; lazy-bootstrap guard
  #509). Off by default.
- `tool_selection` promoted to a package with a size ratchet (F-004, #484).
- Test suites run under 4 pytest-xdist workers; `lang-all` grammar wheels
  included in dev/ci extras (#482, #483).

### Fixed
- Generic-result-cache flag wiring (read the nested value); dropped dead
  `deduplication_strict_mode` + provider-optimization config (F-016e, #501).
- Two cross-test state-pollution defects in sync/async + DB-path plumbing (#490).
- Error-path log content truncation (TD-20 residual, #502).
- `victor-coding` wheel now ships all nested subpackages (#495).
- Narrowed the Laravel storage graph-exclude to specific subdirs (#479).

### Removed
- **F-016 call-graph audit — verified-dead code** (all independently
  re-verified before deletion): orphaned hybrid-compaction subsystem
  (~2,082 LOC, F-015 #487); `HybridDecisionService` + `ExtendedModelSelectorLearner`
  cluster (~4,325 LOC, #493) and its `Extended*Learner` siblings (#500);
  `WorkflowOptimizationComponents` bundle (#494); unwired team credit-attribution
  mixins (#489); unregistered capability step-handlers (#492); orphaned
  post-switch hooks subsystem (#503); the dead `create_step_aware_selector`
  factory, inert provider pool, 8 unread config fields, and the never-supplied
  `ProviderService.health_checker` (F-016j/k/l + h, #508).

## [0.7.3] - 2026-07-05

Patch release: makes the public PyPI install actually work end-to-end.

### Fixed
- **Public install**: `victor-contracts` 0.7.2 is now published to PyPI (Trusted
  Publishing via `release-contracts.yml` + `pypi` environment), so
  `pip install victor-ai` resolves again (#380, #393)
- **Clean-env startup**: declared `packaging` and `numpy` as runtime deps —
  both are imported on the `import victor` / CLI path but were previously only
  satisfied transitively by dev tooling; a bare install crashed at startup (#384)
- **scipy off the CLI path**: `experiments/ab_testing` imports are guarded;
  A/B statistical analysis raises an actionable `pip install "victor-ai[ml]"`
  error instead of breaking CLI startup (#384)
- Stale test-collection class: full-suite `--collect-only` gate on every
  develop PR; quick-tests treats pytest exit 5 (all skipped) as pass (#382)
- `victor-codegraph-v*` tags no longer trigger the victor-ai Release workflow

### Changed
- **`import victor` is lazy (PEP 562)** — drops from importing the whole
  runtime to ~20ms/2 modules; `victor.agent` is a callable module so
  `@victor.agent` and `mock.patch("victor.agent...")` keep working (#390)
- `docker` moved from default dependencies to the `[docker]` extra; all import
  sites already degrade via `DOCKER_AVAILABLE` (#384)
- Deprecation migrations completed internally: no in-repo importers of
  `victor.tools.base` registry re-exports or `victor.workflows.executor`
  remain (shims stay until 0.10.0); `CHAIN_HANDLER_PREFIX` re-homed to
  `victor.workflows.compute_registry` (#387)
- One documented dev-install path: `make install-dev` /
  `pip install -e ./victor-contracts -e ".[dev]"` across README + docs (#383)
- victor-contracts is importable standalone (host-runtime workflow helpers
  resolve lazily; excluded from `__all__` for star-import safety) (#380)


## [0.7.2] - TBD

### ⚠️ Breaking Changes
- **`StreamingChatExecutor.run()` deprecated** — The legacy entry point is now a thin alias to `run_unified()` with `DeprecationWarning` (target removal: 0.8.0). Migrate to `run_unified()` or `AgenticLoop.run_streaming()`. (#199)
- **ToolCategory enum consolidation** — Single authority in `victor.tools.enums`; YAML-derived category views are now validated, not authoritive. (#238)
- **pattern_registry.TaskType collapsed** — 42-member enum migrated to canonical registry; 6 real orphans overridden. (#240)

### Added
- **FEP-0007: Streaming Loop Extraction** — Complete decomposition of `StreamingChatExecutor.run()` into explicit per-turn primitives:
  - Per-turn ACT sub-steps: `_stream_provider_turn`, `_execute_tools_turn` (#180, #181)
  - Per-turn EVALUATE bands: `_evaluate_provider_turn_stops`, `_evaluate_post_tool_turn` (#182, #183)
  - Turn lifecycle: `_extract_task_requirements`, `_apply_run_guidance`, `_initialize_task_intent` (#176-#179)
  - Decision points: `_detect_task_completion_and_mentions`, `_apply_turn_recovery`, `_emit_assistant_turn`, `_handle_continuation_decision` (#184, #185, #187, #189, #190)
  - Single `_stream_turn()` primitive assembling the full per-turn body (#192)
  - Streaming parity battery (14 baseline byte-identical tests) (#186, #188)
  - `AgenticLoop.run_streaming()` over the streaming ACT seam (#195-#197)
  - FEP-0007 cutover: unified streaming onto PPAED loop + legacy removal (#199)

- **Evaluation-Centric Runtime (FEP-0008 + ADR-009-012)**:
  - EVR-1: Trajectory-level evaluation harness (#201)
  - EVR-2: LLM-judge reliability gating (ADR-011) (#202)
  - EVR-3: Rubric-based completion evaluator machinery (ADR-009) (#203, #216, #217)
  - ADR-009: LLM rubric judge + judge-eval harness, completion_strategy threading, A/B harnesses (#216, #217, #219, #223)
  - Vision P6: RL-from-traces with credit-assignment framework (#222)
  - Correlation spine joining offered/invoked/resulted by session+turn (R1) (#224)
  - One canonical default reward; deleted inline reward path (R2) (#225)
  - ToolExperienceStore as projection of durable outcomes (R3) (#226)
  - RL Q-value as sole tool-success signal at Gate 1 (R4) (#227)

- **ADR-013: Unified Temperature Policy**:
  - Single composed TemperatureResolver from 6 scattered paths (Source/Modifier Protocols) (#206)
  - TemperatureSettings group + ProfileConfig.temperatures + settings adapter (#207)
  - Task-hint-aware routing with profile›settings›task-hint›base›0.6 precedence (#208)
  - Streaming cutover + parity regression fixes (#209)
  - Spin-escape ratchet (step 0.05, cap 0.9) + AST boundary guard (#210, #213)
  - Default temperature flip 0.7→0.6 (#243)
  - Recovery ramps folded into shared escalate_temperature (#215)
  - Temperature A/B harness (#214)

- **Tool Supply & RL/Trace Consolidation** (16 PRs: #220-#240):
  - Per-turn tool-supply telemetry (duration, real-output, pruning, follow-ups) (#220)
  - ToolSupplyProfile provider-economics resolver (#228)
  - Cap demotes to STUB instead of dropping tools (#229)
  - Q&A necessity gate returns read-core, not None (#230)
  - Additive session_stable KV tool set (#231)
  - Capability-first prompt-tool split (#232)
  - Single resolve_contract() metadata authority (#234)
  - ACT selection pipeline as explicit ordered stages, on by default (#237)
  - TaskType adapters collapsed onto canonical registry (#236)
  - ToolCategory enum + YAML onto one vocabulary authority (#238)
  - pattern_registry.TaskType collapsed onto canonical registry (#240)

- **FEP-0009: SDK Tool Contract**:
  - Phase 1: `victor_contracts.tools` with ToolContract + trait enums (#245)
  - Phase 2: Duck-typed `resolve_contract()` bridge (version-skew-safe) (#246)
  - Dev story: editable-install local victor-contracts first (#247)
  - Retargeted to 0.7.1 release (#248)

- **ProximaDB CodeGraph Backend (TD-11/12/13)**:
  - Per-repo flag for ProximaDB Code Context Graph backend (#249)
  - Unified ProximaDB correlated collection — vectors + graph on one oid (#250)
  - Optional `proximadb` extra (`proximadb-python>=0.2,<0.3`) (#212)

- **Vertical Tools Extraction**:
  - Core/vertical boundary enforcement via capability_loader (#253)
  - Vertical imports routed through sanctioned pattern; boundary guard test (5/5 pass)
  - ConversationSession extraction + workflow escape hatch purification (#251, #252)

- **Provider Enhancements**:
  - GLM-5.2 registration with context_window() override (fix 128K freeze) (#254)
  - Config-driven provider context windows via `provider_context_limits.yaml` (#255)
  - Z.AI API + KV prefix caching support (#256)
  - Provider cache audit contracts (#257)

- **Tool Improvements**:
  - Grouped command tools (shell-style, standardized args, runtime wiring) (#258-#260)
  - AI attribution logic for commits/PRs + tool folding (#261)
  - Context-aware tool supply stabilization (#258)
  - Lazy load specialty tool schemas (#264)
  - Write-intent guards + action signaling on core tools (#266)
  - STABLE_TOOL_ORDER priority ranking for all 54 session tools (#267)
  - Fold thin CLI wrappers into shell + canonical cwd parameter (#268)

- **Shell & Readonly Hardening**:
  - Expanded readonly validation (bare flags, docker compose, npm, pipdeptree, terraform) (#269)
  - Readonly shell command validation hardening (#270)
  - Browser render mode for web fetch (#271)

- **Chat-UX Polish**:
  - Victor console rendering polish (#265)

- **Auth & Config**:
  - Unified accounts+profiles list, show & env commands, status leak fixes (#168)
  - Convergence-guard thresholds surfaced as ExplorationSettings (#175)
  - Shared TurnEvaluationController — dedupe per-turn guards across agentic loops (#170)
  - Convergence follow-on: FEP-0007, plateau, search-novelty, fulfillment-complete (#173)

- **Docs & CI**:
  - Auto-generate API reference (mkdocstrings) + single-source version stamp (#169)
  - Overview-first tool steering + large-file skeleton hint (#172)
  - Docs-drift gate to ci-fast (#167)
  - Black aligned to 26.3.1 (CI + pre-commit) (#242)
  - ProximaDB Code Context Graph backend documentation (#233)

- **Deps**:
  - typer>=0.15 for click>=8.2 compatibility (#211)

### Fixed
- **Streaming fulfillment criteria** — Now built via real builder API instead of dead code (#184)
- **Tool budget** — Made honestly advisory; removed dead hard-stop (#191)
- **ProximaDB provider lifecycle** — Logs instead of stdout prints (#218)
- **ProximaDB UDS transport** — Respects default transport in embedded config (#273)
- **Conversation semantic search** — Uses correct embedding store method (#277)
- **Bayesian SessionConfig validation** — Asserts threshold ranges (0.0-1.0) with ValueError for out-of-range (#272)
- **Agentic iteration count** — Surfaced correctly for A/B turn metric (#235)
- **Prompt-guard tool names** — Aligned with canonical read surface (grep, not stale code_search hint) (#274)
- **Write/mutation/exploration tool-name sets** — Sourced from unified registry via core_tool_aliases + tool_names (#199)
- **Formatting** — Black applied to proximadb_provider.py (#239)

## [0.7.1] - 2026-06-21

A hardening and chat-UX release: the new `victor ui` chat surface gained controls and
resilience, per-turn cost/token accounting was finished end-to-end, and a sweep of
streaming, tool-selection, governance, and indexing bugs surfaced by live use were fixed.
`victor-contracts` stays at 0.7.0 (no protocol changes).

### Added
- **Chat UI controls & resilience** — stop/cancel an in-flight turn, close-guard so a
  mid-stream disconnect can't tear down the provider, and error recovery (#144)
- **Chat settings panel + session-restore seam** — provider/profile/model/approval controls
  and best-effort replay of a reconnected session's history (#146)
- **`victor ui --profile`** to select an agent profile for the chat surface
- **Informed tool approvals** — the policy ASK prompt now carries tool args and a human
  summary; per-call tool steps, accumulating reasoning, and first-token feedback in the UI (#135)
- **Tool telemetry in chat** — per-call duration, real output, output pruning, and follow-up
  suggestions surfaced as steps (#135)
- **Per-turn cost trace (C0)** — a cost/latency/token footer (L3) and cost-aware model
  routing that biases toward cheaper/faster providers on expensive turns (L4) (#139)
- **Reference-aware tool-result pruning** — context compaction that keeps referenced results,
  enabled by default (L1) (#137, #138)
- **`victor db maintain`** — checkpoint the WAL and reclaim space on the global and project
  databases (#153)
- RL learning-trace merge caching within a task (L2, flag-gated)

### Changed
- **CI split** — lightweight fast checks on `develop`, extensive gating reserved for
  `develop → main`; develop quick-tests scoped to changed-file unit tests (#136, #142)
- Scheduled security scan runs weekly instead of nightly (#145)
- Docs Pages deploy can be triggered on-demand via `workflow_dispatch` (#156)
- New project databases open with `auto_vacuum=INCREMENTAL`; `graph_module_metric_history`
  is capped per module to stop unbounded growth (#153)

### Fixed
- **Streaming cleanup** — the provider SSE stream is now closed on-task across the full
  consumer → resilience → provider decorator chain, eliminating "async generator ignored
  GeneratorExit" / "exit cancel scope in a different task" spam; also corrected the streaming
  `ToolExecutionResult` shape used for plateau/progress accounting (#152, #154, #155)
- **`web_search` reaches the model** — a deliberately-selected web tool is no longer dropped
  by stage pruning or the order-blind post-selection truncation on research-flavored tasks
  (#149, #157)
- **Governance approval in the chat UI** — the interactive ASK approval handler now survives
  the DI container bootstrap (and is registered via the correct API), so ASK-gated tools
  prompt instead of silently denying (#150)
- **No mutation tools forced onto read-only tasks** — write-intent no longer injects
  edit/write/shell on analyze/search/research turns; tool-call loops are detected earlier (#151)
- **`code_search` fails fast** when the semantic indexing provider is absent — falls back to
  literal search in <1s instead of a ~600s index-lock hang (#158)
- **Token accounting** — per-turn input/output tokens are measured end-to-end from provider
  usage and finalized on the service path; Ollama usage surfaced on the streaming done chunk
  (#134)
- **Graph tool** — stop advertising unimplemented modes (`dead_code`, `dynamic_imports`);
  suggest same-file symbols with an unambiguous basename fallback for `file:Symbol` (#125)
- Chainlit 2.x compatibility for chat-UI tool approval

### Security
- Remediated Semgrep SAST findings across workflows, CI, and Docker, and cleared the
  remaining Semgrep OSS findings blocking `develop → main` (#140, #148)
- Upgraded vulnerable dependencies (FastAPI/Starlette, transformers) to clear CVEs (#143)

### Removed
- Superseded standalone Vite UIs (`web/ui`, `ui/`) in favor of the Chainlit `victor ui` (#141)

## [0.7.0] - 2026-06-19

### Added
- **`victor ui`** — a pure-Python Chainlit web chat surface bound to `VictorClient` (streams tokens, renders reasoning and tool calls as steps); behind the optional `chat-ui` extra
- **Human-in-the-loop tool approval** for non-TTY surfaces — `SessionConfig.tool_approval` turns on the governance ASK path for named tools; `register_policy_approval_handler()` registers a surface's approval handler in the DI container
- **Single FastAPI HTTP server** — `/lsp/*` ported onto the core server and new `/credentials/{set,delete,status}` + `/tools/cancel` routes, so the full IDE/extension API surface lives on one server
- **VS Code extension ↔ FastAPI contract test** — guards endpoint drift between the extension client and backend routes
- **VS Code extension** unit harness — vitest + c8 coverage with a `vscode` mock (21 logic-module tests), wired into CI
- **ExtensionManifest** and **ExtensionType** in victor-contracts for vertical capability declaration
- **CapabilityNegotiator** for manifest validation during vertical activation
- **API versioning** (`CURRENT_API_VERSION=2`, `MIN_SUPPORTED_API_VERSION=1`)
- **CallbackCoordinator** for tool/streaming lifecycle callback delegation
- **OrchestratorPropertyFacade** — 37 properties extracted to separate module
- **InitializationPhaseManager** — structured 8-phase runtime initialization
- **ExtensionModuleResolver** — module path resolution extracted from extension loader
- **ExtensionCacheManager** — thread-safe namespaced cache for extensions
- SBOM generation (CycloneDX) in release pipeline
- Tests for `tool_pipeline`, `cqrs`, `workflows/executor`, `sqlite_lancedb` (46 new tests)
- `[embeddings]` optional extra for `sentence-transformers`, `lancedb`, `pyarrow`
- Deprecation warnings on all 5 contrib vertical imports
- TODO/FIXME triage document (81 markers categorized)

### Changed
- **Consolidated to a single HTTP server** — the legacy aiohttp `VictorAPIServer` was removed; `VictorFastAPIServer` is now the sole server and its routers own the full API surface
- **VS Code extension** upgraded to Node 22, TypeScript 5.9, and typescript-eslint 8
- **Orchestrator** reduced from 4,514 to 3,940 LOC via property/callback extraction
- **Extension loader** reduced from 2,049 to 1,897 LOC via resolver/cache extraction
- **protocols.py** decomposed from 3,703 LOC monolith into 9 domain modules with lazy `__getattr__` loading
- **ProviderPool** duplicate removed; wired with `use_provider_pooling` feature flag
- **Settings** flat access now emits `DeprecationWarning` (use nested groups instead)
- Victor-devops: 3 forbidden imports migrated to `victor.framework.extensions`
- 32 documentation files reconciled (provider count 22→24, tool count 33→34)
- Heavyweight dependencies (`sentence-transformers`, `lancedb`, `pyarrow`) moved to `[embeddings]` extra
- `victor chat` no longer exposes `--legacy`; the canonical framework client path is now the only chat path

### Deprecated
- **`FrameworkShim` compatibility surface**
  - Deprecated in: `0.7.0` on `2026-04-30`
  - To be removed in: `v1.0.0`
  - Target removal date: `2027-06-30`
  - Replacement: `Agent.create()` for public callers or `AgentFactory` / `AgentCreationFactory` for internal composition
  - Migration path: `docs/architecture/migration.md`
  - Compatibility shim status: warning-backed shim remains supported through `v1.0.0`
- **`TeamNode*` workflow compatibility aliases** (`TeamNode`, `TeamNodeConfig`, `TeamNodeWorkflow`, `TeamNodeExecutor`)
  - Deprecated in: `0.7.0` on `2026-04-30`
  - To be removed in: `v0.9.0`
  - Target removal date: `2027-03-31`
  - Replacement: `TeamStep*` workflow names
  - Migration path: `docs/architecture/migration.md`
  - Compatibility shim status: warning-backed aliases remain supported through `v0.9.0`
- **`WorkflowGraph` alias from `victor.workflows.graph`**
  - Deprecated in: `0.7.0` on `2026-04-30`
  - To be removed in: `v0.8.0`
  - Target removal date: `2026-12-31`
  - Replacement: `BasicWorkflowGraph` for the simple container or `victor.workflows.graph_dsl.WorkflowGraph` for the typed DSL
  - Migration path: `docs/architecture/migration.md`
  - Compatibility shim status: warning-backed alias remains supported through `v0.8.0`

### Fixed
- **Release pipeline** — the SBOM job installs the in-repo `victor-contracts` before victor-ai (it is not on PyPI), and the native-wheel build passes `--find-interpreter` so maturin finds a CPython under `manylinux: auto`
- Bare `except:` in `experiments.py` → `except (ValueError, TypeError)`
- `_send_rl_reward_signal` test updated for CallbackCoordinator delegation

### Security
- `eval()`/`exec()` audit: only 2 real calls, both sandboxed with `__builtins__: {}`
- SecretStr used for sensitive config fields (17 occurrences)

## [0.6.0] - 2026-03-31

### ⚠️ Breaking Changes
- **NONE** - This release maintains 100% backward compatibility

### Added

**Core Architecture** (Phases 1-7):
- **@register_vertical decorator** for declarative vertical registration with rich metadata
- **VerticalMetadata** dataclass for type-safe metadata extraction (replaces fragile `.replace()` patterns)
- **UnifiedEntryPointRegistry** for single-pass entry point scanning (31x faster: 500ms → 16ms)
- **VersionCompatibilityMatrix** with PEP 440 version constraint checking
- **ExtensionDependencyGraph** with topological sort and circular dependency detection
- **AsyncSafeCacheManager** with lock-per-key caching (eliminates race conditions)
- **OpenTelemetry integration** for production observability and monitoring
- **PluginNamespaceManager** for priority-based plugin namespace isolation
- **VerticalBehaviorConfigRegistry** for dynamic vertical configuration

**Testing & Validation** (Phase 8):
- 224 new tests with 100% pass rate
- 93% average code coverage across all new modules
- Performance benchmarks for entry point scanning and dependency resolution
- Backward compatibility tests validating legacy patterns

**Documentation** (Phase 9):
- Architecture documentation (~1,000 lines) with before/after comparison
- Migration guide (~900 lines) with step-by-step examples
- Complete API reference (~1,200 lines) for all new modules
- Best practices guide (~1,100 lines) for vertical development

**Operations** (Phase 10):
- Rollout plan (~1,500 lines) with 5-stage gradual deployment
- Monitoring dashboards (~1,100 lines) with 4 Grafana dashboards
- Deployment playbook (~1,000 lines) with blue-green procedures
- Legacy deprecation plan (~800 lines) with removal timeline

**Vertical Alignment** (Phase 11):
- All 6 external vertical packages aligned with SDK/framework
- victor-coding, victor-devops, victor-rag updated to v0.6.0
- victor-dataanalysis, victor-research, victor-invest updated to v0.6.0
- Validation script (`scripts/validate_verticals.py`) for automated checking

### Changed

**Performance**:
- Entry point scanning: 9+ independent calls → 1 unified scan (200-500ms startup improvement)
- Scan duration: 500ms → 16ms (31x faster)
- Dependency resolution: 2-5ms for complex graphs
- Cache contention: Single lock → Lock-per-key (enables parallel loading)

**Architecture**:
- Extension loader: 1,897 LOC with SOLID-compliant focused modules
- Vertical metadata: Type-safe extraction replaces fragile string manipulation
- Configuration: Externalized from hardcoded dict to dynamic registry
- Safety rules: Refactored from internal coordinators to framework capabilities

**Code Quality**:
- SOLID principles applied throughout new modules
- Protocol-based design (Interface Segregation Principle)
- Dependency Inversion - depends on abstractions, not concretions
- Single Responsibility - focused, cohesive modules

### Fixed

**Class Name Generation**:
- Fixed: Metadata extraction using pattern matching instead of `.replace()`
- Fixed: Type-safe `canonical_name` extraction preserves naming intent
- Fixed: Display name generation with proper title casing

**Import Boundaries**:
- Fixed: victor-dataanalysis safety rules now use `SafetyRulesCapabilityProvider` from framework
- Fixed: victor-rag safety rules now use `SafetyRulesCapabilityProvider` from framework
- Fixed: Removed forbidden imports from `victor.agent.coordinators.safety_coordinator`

### Deprecated

**Legacy Patterns** (with DeprecationWarnings):
- Class name extraction using `.replace("Assistant", "")` pattern
- Class name extraction using `.replace("Vertical", "")` pattern
- Hardcoded `_VERTICAL_CANONICALIZE_SETTINGS` dict
- Multiple independent `entry_points()` calls (use `UnifiedEntryPointRegistry`)
- Direct `victor.agent.coordinators` imports (use framework capabilities)

**Removal Timeline**: September 2026 (v0.7.0)

### Security

- Safety rule validation prevents dangerous operations
- PEP 440 version checking prevents incompatible framework versions
- OpenTelemetry integration enables security monitoring
- Secret masking in DevOps middleware

### Performance

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Entry Point Scans | 9+ | 1 | 200-500ms saved |
| Scan Duration | ~500ms | ~16ms | 31x faster |
| Startup Latency | Baseline + 500ms | Baseline | 200-500ms faster |
| Dependency Resolution (simple) | N/A | ~2ms | <5ms target ✅ |
| Dependency Resolution (complex) | N/A | ~3-5ms | <10ms target ✅ |
| Cycle Detection | N/A | ~1-2ms | <5ms target ✅ |

### Migration

**For Users**: No action required - all existing verticals work without modification

**For Vertical Developers**: Optional - add `@register_vertical` decorator:
```python
from victor.core.verticals.registration import register_vertical

@register_vertical(
    name="my_vertical",
    version="1.0.0",
    min_framework_version=">=0.6.0",
)
class MyVertical(VerticalBase):
    pass
```

**Documentation**: See `docs/verticals/migration_guide.md`

### Known Issues

1. **Class name construction** in contrib verticals uses lowercase `canonical_name`, causing incorrect camelCase instead of PascalCase (e.g., `ragRLConfig` vs `RAGRLConfig`). External verticals are not affected. Fix scheduled for v0.6.1.
2. **Conversation coordinator** usage in victor-dataanalysis and victor-rag uses internal API. Documented with TODO for future refactoring.

See `docs/verticals/KNOWN_ISSUES_v0.6.0.md` for details.

### Contributors

- Architecture design and implementation: Claude Code AI Assistant
- Testing: 224 tests with 93% coverage
- Documentation: 9,200+ lines across 13 files
- Validation: Automated alignment checking for all 6 vertical packages

---

## [0.5.7] - 2026-03-07

### Added
- Victor-SDK v0.5.7 with zero-runtime-dependency vertical definitions
- Capability negotiation and state externalization (Phase 4)
- Unified victor-ai / victor-contracts versioning with CI enforcement
- Processing/LSP re-export modules for external vertical imports
- CopyOnWriteState thread guard and entry point failure isolation
- Topic-prefix index for O(1) event dispatch
- Collision detection and public extension API for verticals
- Fast CI workflow for quicker feedback

### Changed
- Black formatting applied to 79 files
- FastAPI server hardened against injection, traversal, and data exposure
- SecretStr for API keys to prevent credential leakage

### Fixed
- VS Code extension: handle offline servers in `supportsCapability` check
- Build: victor-contracts built locally in release workflow

## [0.5.6] - 2026-03-01

### Fixed
- Added strawberry-graphql to dev dependencies for GraphQL integration tests

## [0.5.5] - 2026-02-28

### Added
- Initial public release with full framework, 22 providers, 33 tools
- Multi-agent team formations (sequential, parallel, hierarchical, pipeline)
- YAML workflow DSL with StateGraph execution engine
- 9 domain verticals (coding, devops, rag, dataanalysis, research, security, iac, classification, benchmark)
- CLI (Typer) and TUI (Textual) interfaces
- Docker support with multi-arch builds
