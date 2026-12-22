---
fep: "0053"
title: "Typed reply stream"
type: Standards Track
status: Accepted
created: 2026-12-22
modified: 2026-12-22
authors:
  - name: Victor contributors
reviewers: []
---

# FEP-0053 Typed reply stream

## Decision

Accepted on 2026-12-22. The sole maintainer accepted the proposal after an
independent adversarial review and rework, and explicitly waived the rest of the
normal 14-day review period for this proposal. There was no full public comment
window. The waiver does not change the [FEP process](../docs/FEP_PROCESS.md).
Acceptance authorizes implementation. It does not claim a release or a measured
result.

The maintainer decided four points: measure before removing text parsing for a
provider, run none of a reply's calls when one is malformed, send live replies only
to apps that ask for them, and replace completion markers in a separate proposal.

## Summary

Most providers already tell Victor which parts of a reply are text, reasoning and
tool calls. Victor drops most of those labels, joins the parts into plain text, and
then uses pattern matching to guess them back. The guessing deletes parts of
correct answers, can turn an example into a tool call, and makes it unsafe to show
a reply while it is being written.

This proposal keeps the labels. One strict assembler turns provider output into a
finished reply, for streamed and non-streamed requests alike. Only a declared tool
call can run, and reply text is never edited or searched for calls. Live replies
follow as a second step, when no policy inspects them.

This is also the separate proposal that
[FEP-0050](fep-0050-durable-turn-records-and-single-turn-evaluation.md) requires
before the StateGraph executor may stream tokens.

## Motivation

### What happens today

`_sandhi_stream` in `victor/providers/sandhi_transport.py` receives typed events
and emits `StreamChunk` objects. Text goes into `content`, reasoning and refusals
into free-form `metadata`, and tool calls appear only in the last chunk. Later
stages process the text again:

- `response_sanitizer.py` removes text that looks like a leaked call, for every
  model.
- Three parsers search text for calls: the adapters in
  `victor/agent/tool_calling/`, `ToolService.parse_tool_calls`, and
  `extract_tool_calls_from_content` used by the MLX provider. The adapters do so by
  default for Ollama, LM Studio and Google.

### What goes wrong

These are exact results from calling the functions on `develop`. They are not full
chats, and tool approval may still stop a wrongly detected call.

| Reply text | Result |
|---|---|
| Bash block: `git status`, `cat README.md`, `ls src` | Only `git status` is left |
| Bash block: `cat a.py`, `cat b.py`, `ls src` | An empty block |
| `{"name": "read", "arguments": {"path": "a.py"}}` | An empty reply |
| `Use the tag <function> in the XML file.` | `Use the tag  in the XML file.` |
| `<think>plan</think>Answer` | `planAnswer` |
| `To save it, use write(path="notes.txt", content="hi") in your script.` | A `write` call, for Ollama, LM Studio and Google |

The cause is structural. The same characters can be an instruction or an example,
so better patterns move the errors around without removing them.

It also blocks live replies. A prototype filter tried to decide, as text arrived,
which pieces were safe to show. The first version leaked commands and calls. The
safe version delivered one test reply in 12 pieces instead of 119. That filter is
abandoned.

## Research

The papers are preprints and their numbers are the authors' own.

| Source | Finding | Effect on this design |
|---|---|---|
| [CallDiff](https://arxiv.org/abs/2612.17987) | Parsers that skip malformed or undeclared calls hide them from the approval step. The authors' strict parser let none of 12 malformed cases through | A malformed call stops the reply's other calls. No call is dropped silently |
| [Interface-induced trajectory censoring](https://arxiv.org/abs/2609.03966) | Changing only the serving adapter moved one benchmark subset from 0.00 to 0.96 and another from 0.00 to 0.19. Template and parser worked only as a matched pair | A reader is tied to one prompt template |
| [Withholding the completing chunk](https://arxiv.org/abs/2608.10279) | A check that runs after text is released cannot recall it. Simple rules can be checked before each release | Check before showing. Holding the whole reply is our simpler first version |
| [The constraint tax](https://arxiv.org/abs/2605.26128) | A forced tool schema cut one 1.5B model from 91.5% to 48.0% correct calls, although all output was valid | Do not force schemas on small models |
| [Natural language tools, replication](https://arxiv.org/abs/2607.03953) | Small models and models without native tools chose tools better in a plain-language format. Some frontier models did worse | Native calls are not best for every model, so readers can be added |

Established practice agrees on the shape.
[Anthropic](https://platform.claude.com/docs/en/build-with-claude/streaming) streams
typed blocks with a start, deltas and a stop.
[OpenAI](https://developers.openai.com/api/docs/guides/streaming-responses) streams
typed events and says to keep text provisional until the response completes.
[AG-UI](https://docs.ag-ui.com/spec/draft/events/text-messages) (draft) gives each
message an ID. [Ollama](https://ollama.com/blog/streaming-tool) now parses calls in
its server, using each model's template.

## Proposed Change

### 1. One assembler

A single state machine reads provider events and builds the finished reply: text,
reasoning, refusal, raw tool calls and an outcome. Both `chat()` and `stream()` use
it, so they cannot differ in what is allowed to run. It does no I/O and becomes the
incremental stream state that [FEP-0052](fep-0052-shared-rust-core.md) assigns to
the shared core.

Its input is Sandhi's `ChatStreamEventV1`, consistent with FEP-0052's choice of
Sandhi's chat types. Providers that do not use Sandhi emit the same events.

| Provider finish | Outcome | Tool calls |
|---|---|---|
| Stop or tool calls | `completed` | Run if all are valid |
| Length or content filter | `incomplete` | None run |
| Unknown reason | `completed` | Run if all are valid |
| Error or an event out of order | `failed` | None run |
| Cancelled | `cancelled` | None run |

The existing repetition guard ends a reply as `incomplete`, keeping the text up to
the repeat.

### 2. Only a declared call can run

A tool call comes from tool-call events and nowhere else. No later stage searches
reply text for calls or edits it.

- Arguments stay as the provider's raw text until one strict parser reads them.
  Duplicate keys, cut-off JSON and non-object arguments are malformed. They are not
  repaired.
- If any call is malformed, none of that reply's calls run and the model receives
  an error naming the problem. Sandhi already rejects some of these itself. That
  error is mapped to the same message instead of ending the turn.
- A well-formed call to an unknown tool gets an error result, as today, and valid
  calls beside it still run. **Change:** policy now sees the full list, including
  unknown names, before any call runs.

Approval and sandboxing do not change. They remain the protection against a real
but harmful call.

### 3. Readers, only where needed

Some models write reasoning or calls as plain text. A reader at the provider
boundary turns one documented format into the same events.

- A model profile names the reader and its matching template. Nothing is detected
  automatically, and one reader never falls back to another.
- A reader sees only answer text. Its result does not depend on how that text was
  split.
- An unfinished or invalid call is an error, not text and not a guess.

The first reader is for inline `<think>` reasoning, which must exist before clean-up
is removed for models that use it. Call readers are added only for formats that
measurement shows are in use.

A call reader narrows the ambiguity but cannot remove it: a model that quotes its
own exact call format still triggers it. A server that parses calls, such as Ollama,
can make the same mistake before Victor sees the reply. Approval covers both.

One function decides whether a model has native tools: live detection, then the
model profile, then the provider default. Today these sources can disagree.

| Provider | Tools today | Tools after |
|---|---|---|
| Sandhi cloud providers | Native | No change, except for Google's text fallback |
| Google, LM Studio | Native plus text fallback | Native only, unless a reader is added |
| Ollama, model has a tool template | Native plus text fallback | Native only |
| Ollama, no tool template | Text only | None, unless a reader is added |
| MLX | Text only, non-streaming only | None, unless a reader is added |
| Hugging Face, Replicate | None by default | No change |

### 4. Live replies

| Situation | Behaviour |
|---|---|
| A policy inspects replies for this run | Hold everything, check it, then show it |
| It is unclear whether a policy applies | Hold |
| `live_replies: off`, or the app has not asked for live replies | Hold |
| Otherwise | Show text and reasoning as they arrive |

- `live_replies` accepts `auto` or `off`. Nothing can force live output past a
  policy.
- While a reply is held, no delta of any kind leaves the runtime. Reasoning and
  refusals are inspected as well as text, or are not shown.
- A withheld reply runs no tools. The check still finishes before tools start.
- Partial tool arguments are never sent to apps.
- Sub-agents inherit the parent's rule.
- Only the StateGraph executor gains live replies. The older executor is being
  removed.

### 5. The final version counts

Each attempt has its own ID. A retry names the attempt it replaces.

```text
reply_start(reply_id, replaces?)
  content(reply_id) | thinking(reply_id)
reply_end(reply_id, outcome, content?)
```

- Every `reply_start` gets exactly one `reply_end`, unless the consumer has gone.
- `content` in `reply_end` is the authoritative text. It is present for `completed`
  and `incomplete`, and only those are stored in the conversation.
- An app discards what it showed for a reply that is replaced, `failed` or
  `withheld`.
- `withheld` is set by policy and joins the outcomes above.

## Benefits

- Correct answers are not altered, and examples do not become calls.
- Streamed and non-streamed requests follow the same rules.
- Live replies need no filter.
- Guessing code is deleted instead of being ported to Rust.

## Drawbacks and Alternatives

**Drawbacks**

- Models that rely on undocumented formats lose tools until they get a reader.
- A malformed call costs an extra model turn. Today some are repaired.
- A model that leaks template tags into its text will show them. That is a serving
  or template fault.
- Two paths exist during the migration.

**Alternatives**

| Alternative | Why not |
|---|---|
| Improve the patterns | Text alone cannot separate an instruction from an example |
| Filter live text | Tried: it leaks, or it withholds most of the reply |
| Force a JSON schema on every model | Harms small models, and not every server supports it |
| Always wait for the full reply | Safe but slow, and the text is still altered |
| Drop models without native tools | Removes local models that some users rely on |

## Implementation Plan

Each step is its own PR.

1. **Measure.** Add up the parse diagnostics that `ToolService` already records, by
   model and parse method, without content. Fix the task set for step 3.
2. **Assembler.** Add the assembler, the strict argument parser, the reasoning
   reader and `BaseProvider.stream_events()`. Replies are still delivered whole.
3. **Switch models.** Remove clean-up and text search one provider at a time, once
   measurement shows that its text fallback supplies no useful calls or a reader
   covers them.
4. **Live replies.** Add the wire events and the policy rules.
5. **Delete what is unused.**

| Code | Action |
|---|---|
| Call removal and markup clean-up in the sanitizer | Delete |
| Text parsers, in all three places | Delete |
| Path in `continuation_strategy.py` that builds a call from prose | Delete. Nothing runs its result |
| Inline reasoning filter used by the terminal app | Replace with the reasoning reader |
| Garbage detection | Delete. It flags "JSON parsing is slow" as garbage |
| Tool-name validation, schema conversion, capabilities, registry | Keep |
| Repetition guard | Keep, moved into the assembler |
| Output deduplicators | Decide after step 3, from measurement |

**Not included:** replacing the `VICTOR_TASK_DONE::` family of markers with a proper
signal. They have at least eight consumers and need their own measurement, so they
get a separate proposal. Until then the existing code keeps reading and stripping
those exact markers. That is the only allowed edit of reply text.

## Migration Path

- Custom providers can keep `stream()` and `StreamChunk` for one minor release after
  step 3, with a deprecation warning. The default `stream_events()` wraps them. Such
  a provider may have decoded arguments already, so duplicate keys and cut-off JSON
  cannot always be detected until it moves.
- A setting restores the old path per provider for one minor release after step 3.
- When a model has no way to call tools, Victor says so and names the alternatives.

## Compatibility

- **Wire contract v1** gains `reply_start`, `reply_end` and an optional `reply_id`.
  Its documentation says to join `content` events to rebuild the answer, which stops
  being true after a retry. An app must therefore ask for live replies. Others keep
  getting each reply whole, so joining stays correct for them.
- **Turn records** keep `victor.turn.record.v1`. Stored conversations are not
  rewritten.
- **Policies, workflows, plugins and verticals** keep their interfaces.

## Acceptance Criteria

- Each reply in the Motivation table is shown unchanged and runs no tool, except
  that `<think>` text is shown as reasoning for a model whose profile says so.
- `chat()` and `stream()` produce the same finished reply and calls for the same
  provider output.
- For random text, random split points do not change the finished reply or the calls.
- Malformed, duplicate-key and cut-off calls run nothing, and neither does any call
  in a reply that ended on length, a content filter, an error or a policy decision.
- With an inspecting policy, no text, reasoning or refusal reaches an app before the
  check passes. Tests cover sub-agents, retries, errors and cancellation.
- After a disconnect and retry, an app that asked for live replies ends with the
  stored text. An app that did not ask sees only the final attempt.
- The token-streaming tests cover the default StateGraph executor, as FEP-0050
  requires.
- Before each provider switch, the PR states the models, the task count and the
  allowed drop in completed tasks, fixed before the run.
- A guard test rejects code that searches reply text for calls, including in
  `victor/providers/`, unless it is a registered reader.

## Unresolved Questions

- Which call formats deserve a reader? Decide from step 1.
- Should readers move into Sandhi later? They start in Victor because some providers
  do not use Sandhi.

## Review Process

See the decision at the top of this document.

## References

- [FEP-0039 unified agent service API](fep-0039-unified-agent-service-api.md)
- [FEP-0050 durable turn records](fep-0050-durable-turn-records-and-single-turn-evaluation.md)
- [FEP-0052 shared Rust core](fep-0052-shared-rust-core.md)
- [Wire events reference](../docs/api-reference/wire-events.md)
