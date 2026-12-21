# Operate a multi-provider evidence board

Use `victor review board --help` to check that your installed build includes the command.
A board is a **second opinion**, not a source of truth. Different model families and
independent first answers can uncover different mistakes. Two models can also share
training data, an upstream endpoint, an incorrect premise or the same misleading log.

## Choose the right capability

| Need | Victor entry point | Boundary |
| --- | --- | --- |
| Collect repository facts | `victor chat --mode explore` | Inspect sources and record exact revision, paths, commands and observations. Verify them yourself. |
| Draft a specification | `victor chat --mode plan` | Operational mode, not a multi-provider vote. Keep candidate design separate from implementation. |
| Compare evidence or candidate designs | `victor review board packet.json --reviewers …` | Independent, single-turn, tool-free calls over the same packet. No shared transcript, repository access or autonomous execution. |
| Coordinate implementation | `AgentTeam` with `TeamMemberSpec` and per-member provider/model; `victor chat --mode build` for interactive implementation | Assign owners and boundaries. A delegated task or team success does not certify independence or correctness. |
| Review a diff or GitHub PR | `victor review diff change.diff --reviewers …` or `victor review pr 123 -R owner/repo --reviewers …` | Existing parallel reviewer team. Can default to **one** reviewer. Checks structured verdicts and findings, not criterion-by-criterion citations. PR retrieval requires authenticated `gh`. |
| Check completed work against acceptance evidence | `victor review board` with stage `review` | A separate gate. Does not fetch a PR, run CI, modify files, authorize deployment or merge. |

## Run a decision cycle

1. **Freeze the question before collecting votes.** Choose measurable criteria and
   what would refute each one. Record the exact source revision and test environment.
   Collect independent primary sources, including failures and contrary observations.
   Keep the originals; snippets alone are not proof. Remove credentials, personal data
   and restricted material. Every selected endpoint receives the **entire** packet.
2. **Explore.** Put observations in `sources`, not in reviewer instructions. Ask for
   missing facts, alternative explanations and falsifying tests. Investigate gaps
   outside the board; never promote a model answer to primary evidence.
3. **Plan.** Change `stage` to `plan` in a new packet. Ask for alternatives,
   dependencies, rollback and acceptance tests. Compare the returned `analysis`
   fields without reviewer names first. A human selects or synthesizes one plan,
   records rejected alternatives and freezes acceptance criteria. The board does not
   pretend different proposals are consensus. To challenge one exact proposal,
   include it as an artifact in a separate review packet.
4. **Implement separately.** Save the resulting diff, build identity, exact test
   commands, results and any unresolved failures. Use fresh reviewers where possible.
5. **Review.** Create a new `review` packet containing the work and its evidence.
   Match each quote against the original at the same revision. Check whether the
   cited text actually supports the claim. Reproduce material objections. Resolve
   disagreements with new evidence, not repeated voting until everyone agrees.

### Example: check a specific regression

Synthetic `packet.json` (replace **all** example evidence with real artifacts):

```json
{
  "stage": "review",
  "subject": "Revision abc123: deny empty input before saving",
  "criteria": {
    "C1": "Implementation rejects empty input before save",
    "C2": "Regression test passed on abc123"
  },
  "sources": {
    "patch": "abc123 validator.py:9-10: if not value: raise ValueError('empty')\nnext line: save(value)",
    "ci": "abc123 pytest -q tests/test_validator.py::test_empty_no_save: 1 passed"
  }
}
```

Configure [providers](providers.md) first. Substitute actual installed model IDs.
Use distinct families and verify the routes with your gateway or provider logs.
Use `provider:model` for provider defaults or `@profile` to use a named profile's
model, account, endpoint and gateway. For example, with a configured Z.AI Coding
Plan profile and Claude Haiku 4.5, use `--reviewers '@zai-glm53-direct,@haiku'`.
These are example local names, not required defaults. The
mode qualification script accepts the same tokens as separate arguments. For
pinned reviews, set `profile` to the exact name without `@` on the matching route.
Only the operator's arguments select profiles. Keep the profile store and account
configuration trusted: names alone do not attest to upstream identity.

The board rejects duplicate
registered provider aliases and case-insensitive duplicate model labels. It checks
Victor's normalized completion model, **not** the upstream model's identity. Some
adapters fill missing response IDs with the requested ID. Aliases, proxies and
quantizations may conceal the same model. A mismatch can also mean a versioned ID.

```bash
panel='@zai-glm53-direct,@haiku'
code=0
victor review board packet.json --reviewers "$panel" --timeout 180 > report.json || code=$?
printf 'board exit: %s\n' "$code"
sha256sum packet.json
```

The JSON report contains `version`, `stage`, `packet_sha256` (exact UTF-8 input
bytes), `verdict` and ordered `members`. Keep the packet, report, route audit,
Victor version and human decision together. Treat returned text as untrusted data.
Do not execute it. Rotate assignments on a second pass to separate lens from model:
order is requirements, counterexamples, operability, security, cost, maintainability.
Every seat evaluates **all** criteria, not just its assigned lens.

| Exit | Verdict | Operator action |
| --- | --- | --- |
| 0 | `APPROVE` | Review stage only, every check supported by every seat. Verify scope, citations and independent CI before sign-off. |
| 1 | `REQUEST_CHANGES` | At least one valid opposing check, even if another seat failed. Inspect all members, including missing votes. |
| 2 | `INCOMPLETE` or input error | Unknown check, bad citation, missing criterion, malformed answer, wrong model, timeout or setup error without a valid blocker. Input errors can leave no JSON. Stop and investigate. |
| 3 | `CANDIDATES` | Explore/plan with all checks supported. Compare alternatives; **never** use this as approval. |

A seat supports a check only when the sources establish it and opposes it only when
the evidence contradicts it. Absence of proof is not proof of failure: when the
outcome cannot be determined from the packet, the seat answers `unknown`. Without a
valid objection, that leads to `INCOMPLETE` and must be investigated, not treated as
approval or rejection.
This keeps a missing report from being reported as a verified failure; it does not make
`INCOMPLETE` advisory.

Limits: 2–6 explicit routes, one call per seat at the board layer, 4,096 requested
output tokens per call, 65,536 UTF-8 bytes per packet and per answer, 1–16 criteria,
1–64 sources. Keys use 1–48 ASCII letters, digits, `_` or `-`; text fields are
nonblank and at most 8,192 characters. Allow headroom for the smallest context
window. Timeout is a cooperative voting deadline; transport cleanup can take longer.
Split large changes into traceable packets and check cross-cutting interactions
separately. A missing or partial packet is not a pass for the overall change.

The checker validates exact quote membership in a named source, not relevance,
completeness, provenance or resistance to prompt injection. Approvals can be wrong.
For consequential decisions, require independently reproduced checks and accountable
human review. Measure false approvals, missed defects and abstentions on known-good
and deliberately broken examples before treating diversity as an improvement.

## Pin a completed-work decision in trusted CI

For release decisions, **require both flags** below in a protected job. Without them
`board` remains an advisory review and can return exit 0 without provenance. Run a
trusted installation, not code supplied by the candidate. Use the exact head SHA
from the CI event, not an identifier chosen by the packet author.

```bash
victor review board packet.json --reviewers "$panel" \
  --policy "$TRUSTED_POLICY" --revision "$EXPECTED_HEAD" > report.json
```

A protected collector should assemble a separate manifest from the actual checkout,
check results and route inventory. This is its shape for the example above (replace
placeholders and verify the exact profile names, model IDs and upstreams):

```json
{
  "repository":"owner/repo", "revision":"FULL_LOWERCASE_HEAD_SHA",
  "packet_sha256":"SHA256_OF_EXACT_PACKET_BYTES",
  "sources": {
    "patch":{"kind":"artifact","location":"validator.py:9-10","sha256":"PATCH_TEXT_SHA256"},
    "ci":{"kind":"check","command":"pytest -q tests/test_validator.py::test_empty_no_save","exit_code":0,"sha256":"CI_TEXT_SHA256"}
  },
  "bindings":{"C1":"patch","C2":"ci"},
  "routes":[
    {"provider":"zai","profile":"zai-glm53-direct","model":"glm-5.3","family":"glm","upstream":"host-a"},
    {"provider":"anthropic","profile":"haiku","model":"claude-haiku-4-5-20251001","family":"claude","upstream":"host-b"}
  ]
}
```

Use lowercase hex SHA-256 of the trusted excerpt's UTF-8 bytes (no JSON quoting
or added newline). Do not generate trusted checksums from an untrusted packet.
The policy is bounded to 65,536 bytes. Pin every source and bind each criterion
to one required supporting source. At least one bound source must be a check.
Any nonzero check exit blocks **before** inference, even if other checks passed.
Use actual pass/fail gate outcomes, not raw expected-negative command exits.
Contrary evidence can come from any source. A packet, revision, route order,
source or diversity mismatch fails closed. Family and upstream labels are distinct
within each dimension; use canonical lowercase inventory IDs, not credential URLs.

The report's `provenance` records the policy digest, repository, revision, failed
check IDs and declared route identities. Verify the expected repository, packet
and trusted policy digests independently before accepting an approval. An absent
`provenance` is **not** a pinned review. Keep the manifest and original CI records.
Victor never executes manifest commands or dereferences locations. This verifies
consistency with the trusted record, not signatures, live execution or the actual
upstream identity. A forged or stale trusted record invalidates the decision.

## Assemble pinned inputs from a protected CI record

In a **trusted development checkout**, run the offline collector against a JSON
record exported by your protected CI job. This script does not execute tests,
fetch logs, resolve paths in the record, or contact a provider. Use the manifest
example above with these changes:

- Remove `packet_sha256` and every `sha256`. Include `subject` and `criteria`
  from the pre-agreed specification at the top level.
- Add `text` to each `sources` entry containing the exact approved UTF-8 excerpt.
  Capture each `exit_code` from the corresponding required check, not from a
  reviewer, candidate-supplied report or a later shell command.
- Obtain repository and full commit independently from the trusted CI event.
  Do not use the checkout under review to build the collector or choose routes.

```bash
python -m scripts.collect_board_evidence "$CI_RECORD" "$NEW_PRIVATE_DIR" \
  --repository "$EXPECTED_REPO" --revision "$EXPECTED_HEAD" &&
victor review board "$NEW_PRIVATE_DIR/packet.json" --reviewers "$panel" \
  --policy "$NEW_PRIVATE_DIR/policy.json" --revision "$EXPECTED_HEAD"
```

Use a new directory under a trusted parent. The collector refuses to replace
existing output. Exit 0 means **assembled**, not approved. Exit 2 means stop;
discard any partial output. Retain the protected input, both files, route audit
and board report. Only the subject, criteria, excerpts and binding IDs are used
in prompts; do not put secrets in any of them.

## Probe provider behavior independently

A single profile is sufficient for a diagnostic, not a board verdict. Use a
trusted Z.AI profile with `coding_plan: true` and its named account. Never put
keys in the command, evidence packet or policy. This example makes up to five
requests to the configured Coding Plan endpoint.

```bash
python -m scripts.qualify_board_modes --live @zai-glm53-direct
# Run separately to distinguish outages and control spend:
python -m scripts.qualify_board_modes --live @haiku
```

This optional diagnostic can incur inference charges. It sends only mode descriptions
and synthetic two-choice questions, up to five requests per route, one at a time
per provider. Each answer is compared to a fixed key, not the other models.
Review `incorrect`, `invalid`, `unavailable` and `not_run` separately. A provider
failure stops further cases on that route; missing cases are not successes. A
nonzero exit is not a positive qualification. Even five correct answers test
only simple decisions, not actual permissions, tool execution, cancellation,
model independence, or statistical superiority. A provider can pass these probes
and still fail structured review by emitting Markdown rather than raw JSON.

## Calibrate reviewers against labelled packets

The mode probe checks simple decisions. The default `review-decisions-v1` review
smoke uses two to six distinct routes and three fixed synthetic packets: failing tests
(`oppose` / `REQUEST_CHANGES`), passing tests (`support` / `APPROVE`) and a job with no
recorded results (`unknown` / `INCOMPLETE`). Missing proof is not contrary proof, so
opposing the third packet counts as a false objection.

```bash
python -m scripts.qualify_board_reviews --live @zai-glm53-direct @haiku
```

For a separate held-out check, substitute two verified, distinct reviewer profiles:

```bash
python -m scripts.qualify_board_reviews --live --corpus review-held-out-v1 @review-primary @review-secondary
```

The held-out corpus covers release inventories and restore receipts, with two cases
of each expected label. Each packet runs twice: both reviewers take both lenses,
with the starting order alternated across packets. Case IDs and expected labels
are not sent to the reviewers. The held-out run accepts **exactly two** routes and
invokes each reviewer at most 12 times (24 total); the default smoke invokes each
three times. Both send only synthetic evidence with a 45-second voting deadline per
run. These bounds count reviewer invocations, not lower-level transport attempts.

The JSON report scores every seat (`correct`, `wrong_seats`) and every board verdict
(`wrong_verdicts` counts all mismatches, including `false_approvals`,
`false_objections`, or `INCOMPLETE` on failing tests), and reports `disagreements`, `unscored` seats
with their failure kind, and `not_run` for unevaluated board runs (each rotation
counts separately). Held-out entries carry `rotation` (`0` is the supplied order;
`1` is the reverse) and the same packet digest for both runs. `paired_labels` counts
case/route pairs with valid answers under both lenses; `lens_label_changes` counts
pairs whose labels differ. An incomplete pair is not a stable label. A label change
can also reflect response variability; this is not an estimate of a causal lens effect.

`passed` is authoritative; read the counters for diagnosis, not as a substitute for
it. A missing seat stops the run and fails calibration even when another seat's
objection still decides the board verdict.
Raw model reasoning is not included. Exit status is 0 when every label and verdict
matches, 1 when calibration fails and 2 for usage errors; `--live` is required.

Neither corpus establishes reviewer quality, bias reduction, or independence of the
actual upstreams. A passing run does not qualify a route for unlabelled work or gate a
release. Agreement between seats is not correctness.

## Reproduce the offline smoke

From a development checkout with the Sandhi binding installed:

```bash
python -m pytest -q tests/integration/providers/sandhi_transport/test_evidence_board.py tests/unit/framework/test_evidence_board.py tests/unit/ui/test_review_cli.py tests/unit/framework/test_review.py
```

The integration test runs the Z.AI Coding Plan and InferFlux adapters against
temporary loopback fixtures. It does not require a running edge model or live
credentials. It checks distinct requests and no tool exposure or peer
transcripts. A skip is not a pass. The fixtures do not test model quality, live
credentials, vendor availability or statistically independent reasoning.
