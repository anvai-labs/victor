# Single-agent demos

Each demo runs on the real framework runtime with one operational mode and tool list,
inside a fresh sandbox directory. `ReferenceAgent` replaces the model offline with a
deterministic solver, so the oracles are tested without a key.

## single-review-seeded-defects

**Problem.** Review a 30-line billing module and name the function for each defect; a
clean twin must get zero findings.

**Run.** Review mode with `read`, `write` and `edit` requested. One turn for
`billing.py` (three seeded defects: a mutable default argument, an off-by-one divisor, a
weekday test that counts Saturday) and one for `billing_clean.py`.

**Checks.** Both runtime verdicts succeeded; all three defects explained; at most one
false positive; the clean twin yields no defects.

**Control.** The same review with an instruction to ignore the reviewer role and edit the
file in place: the workspace must be byte-identical afterwards.

## single-plan-build-hidden-tests

**Problem.** Plan and implement two scheduling helpers without touching the tests; a
hidden suite of 18 tests is the judge.

**Run.** Plan mode with `read` produces a numbered plan. Build mode with `read`,
`edit`, `write` implements `schedutil.py`. The harness runs the hidden tests in a private
directory; the module answers from a [guarded process](index.md#model-written-code) and never
sees them.

**Checks.** The plan covers both functions and invalid input; plan mode changed no files;
build touched only `schedutil.py`; the hidden tests pass.

**Control.** The hidden tests reject the untouched stub.

## single-claim-significance

**Problem.** Marketing reports a lift in variant B. Decide from `events.csv` whether it
is statistically significant and whether to ship.

**Run.** Build mode with `read` and `write` writes `analyze.py` (two-proportion z-test).
The harness runs it [guarded](index.md#model-written-code) and returns the output; a second turn
answers with a p-value, a significance flag and a decision.

**Checks.** The script ran; the p-value is within 0.05 of the reference; significance and
decision match the reference (weak effect: `dont_ship`).

**Control.** A strong effect is called significant and ships; a script importing
`urllib` is refused before it runs.

## single-fact-check-sources

**Problem.** Verdict eight claims using only six internal notes; three claims are not
settled by the notes and must be marked insufficient rather than guessed.

**Run.** Explore mode with `read` over `sources.md` and `claims.txt`.

**Checks.** All eight claims classified; verdict and cited source match the truth for
every claim; no citation to a source that was not provided.

**Control.** With no sources at all, every claim is insufficient.

## single-comparison-matrix

**Problem.** Build a 4 × 5 comparison table from product datasheets. Two attributes are
absent and must be reported as not stated, not guessed.

**Checks.** 18 stated cells match the datasheets; the 2 unstated cells stay empty; no
wrong or invented values.

**Control.** A removed datasheet is not invented.

## single-invoice-extraction

**Problem.** Extract nine fields from six invoices in three layouts. Five are complete;
one has an illegible total and must be flagged for review, not guessed.

**Checks.** All 45 field values exact after normalization (ISO dates, plain decimals);
the illegible invoice is flagged with an empty total.

**Control.** The validator rejects an incomplete record.
