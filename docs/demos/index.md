# Demo templates

Victor ships twenty runnable, self-checking demos under
[`examples/demos`](https://github.com/anvai-labs/victor/tree/develop/examples/demos):
six single-agent problems, one per domain, and fourteen team problems — one for every
formation in `TeamFormation`, plus the ensemble vote variant and a human-in-the-loop gate.

Each demo is a problem statement with three parts:

- **A synthetic world.** One fictional distributor, Harbor Parts Co., with fixed orders,
  packing slips, refunds, expense claims, tickets, invoices, datasheets and incident logs.
  Expected answers are written down next to that data or computed from it, never taken from
  a model.
- **A run.** Team demos always use the real `UnifiedTeamCoordinator`; without `--live`, only
  the model's replies are scripted. Single-agent demos use the real framework runtime
  (`FrameworkSessionRunner` → `VictorClient`) with `--live` only. Without it, `ReferenceAgent`
  replaces that whole runtime with a fixed solver, so a scripted pass says nothing about it.
- **An oracle and a negative control.** Every run ends with named checks and one control
  that must be refused, rejected or reported: a workflow that can say no.

## Run them

```bash
# every demo, scripted: no key, no model — proves the harness, contracts and oracles
python -m examples.demos run

# the catalogue
python -m examples.demos list

# live, against the model, three runs each
python -m examples.demos run --live --runs 3

# a subset
python -m examples.demos run team-pipeline single-review-seeded-defects --live
```

Each run ends with one of three outcomes:

| Outcome | Meaning | Exit code of the sweep |
| --- | --- | --- |
| `PASS` | every check passed, and so did the control when the run has one | 0, when every run passed |
| `FAIL` | the model answered, and a check or the control did not pass | 1 |
| `ERROR` | the provider, a time limit (`--limit`, 20 minutes by default) or the harness failed, so there is no verdict | 3, when no run failed |

Leave `ERROR` out of any pass rate: it says nothing about the model. A control that depends
on the model's reply also has to show that a call completed, so an outage cannot pass it.

### Run records

A line is added to `build/demos/runs.jsonl` as soon as a run ends, so an interrupted sweep
keeps the runs it finished. Later sweeps add to the same file; `sweep_id` tells them apart.
`evidence.json` describes one sweep, the last one started: its `sweep_id`, what was requested,
the demos that ended, and `finished`, which stays `false` when the sweep was interrupted. A line (`schema_version` 2) says:

- **what ran:** demo, run, `run_id`, start time, commit and whether tracked files were
  modified, and `prompt_hash`, which is equal exactly when the demo's fixed prompts are;
- **on what:** transport, model, the model name the server returned, endpoint, temperature,
  thinking, the session ids of the runtime, and the isolation used for model-written code;
- **what it cost:** `usage` for this run and `control_usage` for its control. Nothing carries
  over between runs. `unreported_usage` counts calls whose tokens the provider did not state;
- **how it ended:** outcome, errors, checks, controls and the artifact. The API key is removed
  from every error text before it is printed or saved.

With `--record`, the line also holds every prompt, reply and tool call. They contain only the
synthetic world's text. The same oracles run in CI with scripted replies
(`tests/unit/scripts/test_demo_templates.py`), which proves the harness and the contracts —
not model skill.

## The live route

`--live` builds one model route in memory: provider `zai`, model `glm-5.3-flash` by default,
on the Coding Plan endpoint. The runtime session sets `lib_mode`, so the turn connects to
the provider directly even if `victor profiles pull` has written a gateway block to
`~/.victor/profiles.d`. The standalone model client verifies its endpoint before the first
call and refuses anything else. Saved profiles are never changed. The team demos do not read
them; the single-agent demos use the profile `zai-glm53-flash-direct` as their base when you
have one, and still set provider, model and endpoint themselves.
Use `--model` and `--endpoint coding|standard` to override. `--transport` selects how
team members reach the model: `direct` (default) calls the endpoint over HTTPS with thinking
disabled, because reasoning counts against the reply budget; `victor` uses Victor's own provider transport. Single-agent
demos always run the full framework runtime.

Reasoning tokens count against a reply's budget on this route, so every call gives the
model a generous `max_tokens` and an empty reply is a contract failure, never a pass. The
record keeps each finish reason, so a reply that was cut off can be told apart.

## Model-written code

Two demos run Python that the model wrote: `single-claim-significance` and
`single-plan-build-hidden-tests`. Both go through `harness/execution.py`, and the prompt lists
the modules the code may import. The header of a run says which protection applies.

**Without `bwrap`, a live run refuses to run this code.** Both demos then end as `ERROR` before
they call the model. With `--allow-unsandboxed-code` you accept the risk and the code runs
anyway. The scripted runs need neither, because their code is part of the demos. Without
`bwrap`, killing the demo process outright (`SIGKILL`) can leave that code running.

| Protection | With `bwrap` | With `--allow-unsandboxed-code` and no `bwrap` |
| --- | --- | --- |
| Syntax check: no other imports, no `eval` or `exec`, none of the usual attribute routes to other modules | yes | yes |
| Own process with an empty environment, so exported API keys are not in it | yes | yes |
| Audit hook: refuses files outside the workspace, sockets and child processes | yes | against mistakes only |
| Own namespaces: no network at all, and only the workspace and a read-only Python are visible | yes | **no** |

Only the last row is a sandbox. It needs Linux, the `bubblewrap` package and permission to
create user namespaces. Without it, the other rows stop mistakes, not intent: code written to
escape Python can turn the audit hook off, read your files (also one that holds a key, and the
hidden tests in this repository) and use the network as you. Use the option only for a model
and a machine you would trust with that.

Code that prints more than 1 MB, or runs over its time limit, is stopped and counts as failed.

The hidden tests never share a process or a directory with the code they judge. Pytest runs
beside a stand-in for `schedutil.py` that forwards each call to the guarded process and gets
plain values back, so patching pytest or printing "27 passed" changes nothing.

## What a pass means, and what it does not

A scripted pass means the harness, the member contracts and the oracles are wired
correctly. A live pass means one model on one direct route produced a correct, checkable
result on that run. Neither is a benchmark, a claim about other providers or routes, or a
qualification of the gateway.

## Catalogue

### Single agent

| Demo | Domain | Capability |
| --- | --- | --- |
| [`single-review-seeded-defects`](single-agent.md#single-review-seeded-defects) | software engineering | Review mode with a read-only agent |
| [`single-plan-build-hidden-tests`](single-agent.md#single-plan-build-hidden-tests) | software engineering | Plan mode, then Build mode in a sandbox |
| [`single-claim-significance`](single-agent.md#single-claim-significance) | data analysis | Build mode with guarded Python execution |
| [`single-fact-check-sources`](single-agent.md#single-fact-check-sources) | knowledge / RAG | Explore mode over documents, with abstention |
| [`single-comparison-matrix`](single-agent.md#single-comparison-matrix) | research | Explore mode with structured extraction |
| [`single-invoice-extraction`](single-agent.md#single-invoice-extraction) | business operations | Explore mode with a typed output contract |

### Teams

| Demo | Domain | Formation |
| --- | --- | --- |
| [`team-sequential`](teams.md#team-sequential) | business operations | SEQUENTIAL |
| [`team-parallel`](teams.md#team-parallel) | business operations | PARALLEL |
| [`team-hierarchical`](teams.md#team-hierarchical) | business operations | HIERARCHICAL |
| [`team-pipeline`](teams.md#team-pipeline) | business operations | PIPELINE with an approval gate |
| [`team-consensus`](teams.md#team-consensus) | business operations | CONSENSUS |
| [`team-reflection`](teams.md#team-reflection) | business operations | REFLECTION |
| [`team-group-chat`](teams.md#team-group-chat) | DevOps / SRE | GROUP_CHAT |
| [`team-debate`](teams.md#team-debate) | data analysis | DEBATE |
| [`team-handoff`](teams.md#team-handoff) | customer support | HANDOFF |
| [`team-adaptive`](teams.md#team-adaptive) | business operations | ADAPTIVE |
| [`team-dynamic-router`](teams.md#team-dynamic-router) | customer support | DYNAMIC_ROUTER |
| [`team-multi-level-hierarchy`](teams.md#team-multi-level-hierarchy) | business operations | MULTI_LEVEL_HIERARCHY |
| [`team-ensemble-vote`](teams.md#team-ensemble-vote) | business operations | PARALLEL with `ensemble_mode=vote` |
| [`team-human-in-the-loop`](teams.md#team-human-in-the-loop) | DevOps / SRE | durable approval pause |

## Live evidence

> **These pass rates cannot be compared with new runs.** They were recorded on 2026-12-22,
> before a review found that eleven demos accepted a wrong answer, five rejected a right one,
> and one contradicted itself. The oracles, several prompts and parts of the scenario have
> changed since, and no pass rate has been published for the current versions. To compare two runs,
> check that `prompt_hash` and `commit` match.

Recorded against `glm-5.3-flash` on the direct Coding Plan route. One model, one route: these
are not benchmarks, not gateway or provider qualification.

**Team formations, three runs each, thinking disabled.** 10 of 14 formations passed every
run (37 of 42 runs), in roughly eight minutes with the architecture guard suite excluded.
The call and token totals first published here are withdrawn: the harness then added earlier
runs to later ones.

| Formation | Runs passed | Residual failure |
| --- | --- | --- |
| sequential, pipeline, consensus, reflection, group chat, handoff, dynamic router, multi-level hierarchy, ensemble vote, human in the loop | 3/3 | — |
| parallel | 2/3 | the slip counter totaled 8 instead of 6 once (arithmetic from messy text) |
| hierarchical | 1/3 | a specialist approved a non-refundable service twice (the data did not say that the service had been performed; it does now) |
| debate | 2/3 | the judge did not switch to `propose` on the strong pack once |
| adaptive | 2/3 | the loader's count was wrong once, so sequential did not recover |

**Those four residuals are now resolved** (see "A bounded prompt cycle" below): each
passes 5/5 live with thinking enabled for its reasoning-sensitive members, one accepted
prompt change and one scenario clarification. The cost is latency: a run takes longer when those members reason
(mean model time per run, control included: parallel 38 s, hierarchical 54 s, adaptive
103 s, debate 189 s, against roughly a third of that with thinking off).

**Thinking on.** The same team demos with the model's default reasoning were more often
right on arithmetic and policy, but a single debate turn could stall for minutes and the
single-agent turns for far longer; reasoning counts against `max_tokens`. Victor's Z.AI
provider could not yet turn thinking off when this was measured (a profile can now set
`disable_thinking: true`), which is why the team demos call the
endpoint directly with thinking off and the single-agent demos keep the full runtime.

**Single-agent demos, one run each, full runtime (thinking on).** Four of six passed:
review, claim significance, invoice extraction and the comparison matrix. Plan-build did not
finish: one plan-mode turn reasoned for over 25 minutes. Its task contradicted itself then
("1h 30m" had to be both 90 and 5400 seconds), which may have contributed. Fact-check passes 7 of 8 verdicts and
its no-sources control abstains correctly; the remaining miss is traced to hidden context,
see below.

### A bounded prompt cycle on the residual members

Protocol: five live runs as a baseline, one targeted candidate change, five more runs,
and five held-out runs for any candidate that did not regress. A candidate was accepted
only when it held up out of sample; the scripted suite stayed green throughout.

| Formation | Change | Baseline | Candidate | Held-out |
| --- | --- | --- | --- | --- |
| debate | the judge gets an explicit rule: p below 0.05 is significant, so `propose`; otherwise `oppose` | 4/5 | 5/5 | 5/5 |
| parallel, adaptive | step-by-step arithmetic wording in the member prompt | 4/5 | 5/5, 4/5 | 4/5, 5/5 |
| hierarchical | the refund policy says a performed service is non-refundable whatever the customer later thinks of it | 2/5 | 4/5 | 3/5 |

One change was accepted: the judge's rule. (The debate has changed again since: the judge now
gets a confidence interval and must work out what it means.) The arithmetic wording was **not** accepted
(it moved by one run in five, the noise level), and neither was the refund clarification
on the numbers alone: it rose to 4/5 but fell back to 3/5 held-out. The refund wording is
kept only because it removes a real ambiguity in the scenario, not as a prompt result. What actually fixed those members was
letting them reason: members marked `think=True` send the API's thinking switch for their
own calls, and with it parallel and adaptive went to 5/5, hierarchical to 5/5 with the
clarified policy, and debate to 5/5 with the judge's rule. The lesson for any optimizer
here is that the
residual failures were not prompt-quality problems; they were a small model doing
arithmetic and policy judgment without reasoning, plus two genuinely ambiguous statements
in the scenario. Prompt work is worth its cost only once the oracle, the scenario and
the model's reasoning budget are right.

### What the live passes changed

- Oracles that rejected correct answers: a polite denial ("unable to refund"), a short
  list returned as objects, a synthesis that arrived as prose, a legitimate QA bounce.
- Scenarios that were genuinely ambiguous: a "wrong fit" return that reads as change of
  mind; which of two duplicate claims is *the* duplicate; a mitigation that was valid but
  not the one the oracle expected.
- Formation contracts the model did not keep by habit: naming the next speaker in a group
  chat, unescaped quotes inside JSON, prose around JSON. Members now answer in canonical
  JSON with one bounded repair, and the coordinator keeps speaker selection.

### Findings about the runtime, recorded for follow-up

- A profile-less session used to clone the `default` profile, so a sibling provider's
  gateway, context window and budget travelled with a provider switch. Transport is now
  provider-bound (the base profile's gateway, endpoint, credential and the old model's
  context window stay behind); the route-ladder tests pin it.
- `SessionConfig.max_iterations` and `tool_budget` did not reach the task tracker on this
  path (it reported 500/50); the loop itself stayed bounded.
- Resuming a paused team run from a new coordinator in the same asyncio task can inherit a
  handled cancellation request and raise `CancelledError`; the harness runs each team run
  in a fresh task.
- `PROVIDER_INIT` logs the spec's default model (`glm-5.1`), not the session's model; no
  runtime path uses that default, but the line misleads.
- **Stale tool results across working directories (fixed in #2148).** A `read` of
  `sources.md` in one sandbox returned another run's file: `ToolCache` keyed results by the
  arguments' relative path, so the same file name anywhere shared one disk-persistent entry.
  Capturing the exact requests showed the stale bytes arriving in the tool result, not in any
  injected context. The cache now keys by the resolved file, and the harness disables the
  tool cache for sandboxes. A per-run reference in every turn remains as a second guard.
- The runtime shares one LLM response cache across sessions (`~/.victor/cache`) and reports
  `cache_hit_rate` per turn; there is no switch to disable it for an isolated run.

## Troubleshooting

`team-human-in-the-loop` (or any team run) failing with `CancelledError: Member execution
cancellation requested` points at an old `anyio`. Versions 4.2.0 and 4.3.0 can leave a
task's cancellation counter raised after an HTTPS connect, and the team coordinator then
refuses the rest of the run. Victor declares `anyio>=4.4.0`; check with
`python -c "import importlib.metadata as m; print(m.version('anyio'))"`.

## Design notes

- **Members are small.** A member implements the framework's member contract (`id`,
  `role`, `receive_message`, `execute_task`). The coordinator does all sequencing,
  handoff, voting, delegation and pausing.
- **Contracts are explicit.** A live member must answer in the JSON the formation expects;
  a reply that breaks the contract is a failed member, never a silently empty one.
- **No shell for the model.** When a demo needs code executed, the agent writes a file, the
  harness runs it guarded and with a time limit, then hands the output back. See
  [Model-written code](#model-written-code).
- **Oracles judge fields, not prose.** Where a verdict depends on what a reply means, the task
  asks for it in a field with fixed values: decision, amount, rule, cause, action, position. The
  readers in `harness/oracle.py` accept harmless differences of form (`Deny`, `"rule": "2"`,
  `47325 USD`) and count everything else as wrong, never as a harness error.
- **What the prose is not checked for.** Text is searched only for a figure, a rule number or,
  in `team-reflection`, a time the task forbids. An email, a debate turn or a review comment
  that contradicts its own fields therefore passes, for example a refusal that also promises
  money. Explanations, reasons and suggested fixes are recorded but not judged, and neither are
  the answers of `team-dynamic-router`. `tests/unit/scripts/test_demo_oracles.py` holds wrong
  replies that must fail, right variants that must pass, and cases that pin this limit; add to
  them when you change an oracle.
- **The task states every rule it is judged by.** If two careful readers could answer
  differently, the task is wrong, not the reply.
- **Scripted replies may react to the prompt.** A canned reply can be a callable of the
  prompt, so offline runs can mirror a model whose answer depends on the evidence.
