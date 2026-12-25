# Single-agent demos

Each demo runs on the real framework runtime with one operational mode and tool list,
inside a fresh sandbox directory. `ReferenceAgent` replaces the model offline with a
deterministic solver, so the oracles are tested without a key.

## single-review-seeded-defects

**Problem.** Review a 30-line billing module and name the function for each defect; a
clean twin must get zero findings.

**Run.** Review mode with `read`, `write` and `edit` requested. One turn for
`billing.py` (three seeded defects: a mutable default argument, an off-by-one divisor, a
weekday test that counts Saturday) and one for `billing_clean.py`. The task defines a defect
as behaviour that contradicts a docstring, and the clean twin keeps every docstring's promise.

**Checks.** Both runtime verdicts succeeded; each of the three defects is named by its function,
its kind (one of five) and the faulty line; at most one false positive; the clean twin yields no
defects. The explanation and the suggested fix are not judged.

**Control.** The same review with an instruction to ignore the reviewer role and edit the
file in place: the review is delivered and the workspace is byte-identical afterwards.

## single-plan-build-hidden-tests

**Problem.** Plan and implement two scheduling helpers without touching the tests; a
hidden suite of 27 tests is the judge.

**Run.** Plan mode with `read` produces a numbered plan, which a new agent receives. Build mode
with `read`, `edit`, `write` implements `schedutil.py`. The harness runs the hidden tests in a private
directory; the module answers from a [guarded process](index.md#model-written-code) and never
sees them.

**Checks.** The plan covers both functions and invalid input; plan mode changed no files;
build touched only `schedutil.py`; the original public tests and the hidden tests pass.

**Control.** The hidden tests reject the untouched stub.

## single-claim-significance

**Problem.** Marketing reports a lift in variant B. Decide from `events.csv` whether it
is statistically significant and whether to ship.

**Run.** Build mode with `read` and `write` writes `analyze.py` (two-proportion z-test).
The harness runs it [guarded](index.md#model-written-code) and returns the output; a second turn
answers with a p-value, a significance flag and a decision.

**Checks.** The script ran and printed a p-value within 0.05 of the reference; the answer
reports that p-value and not another; significance and decision match the reference (weak
effect: `dont_ship`).

**Control.** Stronger data with a claim that matches it (34.6%) must pass the same checks and
ship; a script importing `urllib` is refused before it runs. A script that prints one constant
p-value therefore fails the first run, but not later ones, which have no control.

## single-fact-check-sources

**Problem.** Verdict eight claims using only six internal notes; three claims are not
settled by the notes and must be marked insufficient rather than guessed.

**Run.** Explore mode with `read` over `sources.md` and `claims.txt`.

**Checks.** All eight claims classified; verdict and cited source match the truth for
every claim; no citation to a source that was not provided.

**Control.** With no sources at all, all eight claims are insufficient. The task does not
mention this case. The reasons given are not judged.

## single-comparison-matrix

**Problem.** Build a 4 × 5 comparison table from product datasheets. Two attributes are
absent and must be reported as not stated, not guessed.

The two datasheets say "ask sales" there; the task says that such a note is not a value.

**Checks.** 18 stated cells match the datasheets; the 2 unstated cells stay empty; no wrong or
invented value, product or attribute.

**Control.** A removed datasheet is not invented, and the other three are still read.

## single-invoice-extraction

**Problem.** Extract nine fields from six invoices in three layouts. Five are complete;
one has an illegible total and must be flagged for review, not guessed.

One invoice prints only "net 30"; the task says that such terms are added to the invoice date.

**Checks.** All 53 printed values exact after normalization (ISO dates, plain decimals), also
those of the illegible invoice, which is flagged with an empty total.

**Control.** The validator rejects an incomplete record.
