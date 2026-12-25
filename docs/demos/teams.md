# Team formation demos

Every formation in `TeamFormation` has exactly one template that drives it, plus two
variants. All of them run on the real `UnifiedTeamCoordinator` with members that
implement the framework's small member contract; the coordinator owns every sequencing,
handoff, vote, delegation and pause. CI asserts the mapping is complete.

| Formation | Demo | What the formation requires of members |
| --- | --- | --- |
| SEQUENTIAL | [`team-sequential`](#team-sequential) | each member reads `previous_output` |
| PARALLEL | [`team-parallel`](#team-parallel) | independent members; redundancy-tolerant by contract |
| HIERARCHICAL | [`team-hierarchical`](#team-hierarchical) | the supervisor returns `delegated_tasks`; specialists get one task each; the supervisor synthesizes |
| PIPELINE | [`team-pipeline`](#team-pipeline) | the next member receives the previous member's actual output |
| CONSENSUS | [`team-consensus`](#team-consensus) | votes compared by `consensus_key`; rounds with previews |
| REFLECTION | [`team-reflection`](#team-reflection) | a generator and a critic; the critic's verdict ends or continues the loop |
| GROUP_CHAT | [`team-group-chat`](#team-group-chat) | a JSON `{content, done, handoff_to}` contract in a shared transcript |
| DEBATE | [`team-debate`](#team-debate) | alternating speakers, then a judge member named in context |
| HANDOFF | [`team-handoff`](#team-handoff) | an unfinished turn must name a different peer |
| ADAPTIVE | [`team-adaptive`](#team-adaptive) | every member reports a `quality_score` |
| DYNAMIC_ROUTER | [`team-dynamic-router`](#team-dynamic-router) | a keyword route table; the first member is the default |
| MULTI_LEVEL_HIERARCHY | [`team-multi-level-hierarchy`](#team-multi-level-hierarchy) | an explicit member tree; leaves compute, internal nodes synthesize |
| PARALLEL + `ensemble_mode=vote` | [`team-ensemble-vote`](#team-ensemble-vote) | `{vote_key, answer}` proposals; a strict majority decides |
| SEQUENTIAL + approval pause | [`team-human-in-the-loop`](#team-human-in-the-loop) | a member returns `awaiting_approval`; a human decision resumes |

## team-sequential

**Problem.** Two refund emails flow through intake, a policy clerk and a reply writer.
Each member must build on the previous member's actual output.

**Checks.** Order is intake → policy_clerk → writer; RR-501 approved at $84.00 and
RR-503 denied (services are non-refundable); each member received the previous member's
exact output; intake kept the amounts; each email reports the right decision, amount and rule
in its fields, and its text shows $84.00 or rule 3. Whether the rest of the text agrees is not
checked.

**Control.** The oracle rejects an approve-everything clerk.

## team-parallel

**Problem.** Two counters independently compute unshipped units, one from the order book
and one from messy packing slips. Each counter gets only its own source; the slip counter's
order book does not say what was shipped.

**Checks.** Both counters reported and succeeded, and neither saw the other's report; both
counts equal 6 units across SO-1002 and SO-1004; the slip counter flags the unknown order
SO-1009.

**Control.** PARALLEL tolerates a failed member by contract and names it in the output;
a both-required gate rejects that partial result. This is a property of the formation,
not a bug: redundancy is why PARALLEL exists. When both reports are required, gate on it.

## team-hierarchical

**Problem.** A supervisor splits four refund requests between a parts specialist and a
services specialist, then synthesizes their decisions into one summary with a total.

**Checks.** Two delegated tasks, parts first and services second, no request in both; each request decided
exactly once; decisions match the policy; the synthesis repeats all four and totals $32.75.

**Control.** A supervisor that does not delegate gets no synthesis phase.

## team-pipeline

**Problem.** A live analyst extracts shipments from messy packing slips and hands its
report to a live reviewer, who checks it against the order book. The audit publishes
only on approval.

**Checks.** The reviewer approved and the audit was published; it names SO-1002 and
SO-1004 with 6 unshipped units; analyst and reviewer flag SO-1009; the analyst reports every
slip with its own quantity, whatever the reviewer said; the reviewer received the analyst's
actual output.

**Control.** A 5-unit analyst report is rejected by a deterministic reviewer and no audit
is published.

## team-consensus

**Problem.** Three auditors independently list the expense claims that break policy.
Agreement needs two of three; later rounds show the other votes.

**Checks.** Consensus reached within three rounds; the list that at least two members agreed on
is exactly the four violating claims.

**Control.** A 2–2 committee never reports consensus and stops at the round limit instead
of picking a winner.

## team-reflection

**Problem.** Draft a refund reply for a change-of-mind return: approved under rule 4 with
a 15% restocking fee, so exactly $16.99, and no promised transfer date.

**Checks.** The critic is satisfied within the round limit; the final draft's fields approve
$16.99 under rule 4 with a $3.00 fee and no promised arrival; its text shows $16.99 and rule 4
and names no date, weekday or number of days except the two the task allows. A vaguer promise
in the text, such as "by the end of the month", is not noticed.

**Control.** An unsatisfiable critic stops at the round limit, unsatisfied.

## team-group-chat

**Problem.** Three engineers pool observations about a checkout outage in a shared
transcript. The chat ends as soon as both the root cause and a mitigation are on the
record.

**Checks.** Stopped by the operator's predicate, not by running out of turns; all three
engineers spoke. Each engineer states a cause and a mitigation from a fixed list next to the
message; the chat ends when nobody disputes the missing index and only right mitigations are
proposed. The messages themselves are not judged.

**Control.** A chat that never converges ends at `max_turns` as a failure.

## team-debate

**Problem.** Two debaters argue over shipping a checkout change whose lift is not
statistically significant. The evidence pack gives a confidence interval that includes zero,
not a p-value. A judge must rule for the side the evidence supports.

**Checks.** The judge rules for `oppose` and `dont_ship`; the verdict cites a figure from the
pack; both debaters spoke twice before the judge, stated their own side as their position and
cited a figure in every turn. The quality of the arguments is not judged.

**Control.** With an interval above zero, the same members must end in `propose`.

## team-handoff

**Problem.** A billing ticket and a login ticket each travel from triage to the right
specialist and then to QA, which closes the ticket only when the fix is specific.

**Checks.** Each ticket followed its expected path, was closed by QA with `done`, and got a fix
whose action and target, both from a fixed list, fit the ticket.

**Control.** A self-handoff is refused by the formation and no later member ran.

## team-adaptive

**Problem.** A loader and a checker verify the stock count. In parallel the checker has
nothing to check and fails; the team must switch once to sequential and succeed within
its budget.

**Checks.** Exactly one topology switch, from parallel to sequential, finishing in
sequential with success.

**Control.** With no switch budget the team stays parallel and fails honestly.

## team-dynamic-router

**Problem.** Route six support tickets to billing, technical, security or the generalist.

**Checks.** All six tickets routed to the right member; every route records its reason. The
routes are judged, not the answers.

**Control.** Two matching keywords: the first listed wins. No matching keyword: the
default generalist, never a specialist. Keyword routing is literal and order-dependent.

## team-multi-level-hierarchy

**Problem.** Weekly sales from four stores are summed by clerks, rolled up by two
regional managers and totaled by a director. The expected total is $47,325.

**Checks.** Every node ran exactly once; every level reports the right amount; the
director totals $47,325.

**Control.** A tree naming an unknown member is refused before any model call.

## team-ensemble-vote

**Problem.** Three members read the same invoice and vote on its total. One misreads
2,570.94 as 2,507.94. A strict majority must carry the right answer.

**Checks.** Every member sees the ensemble as successful; the majority decision is
$2,570.94; every answer equals its vote; the transposed vote is the minority.

**Control.** Two wrong votes against two right ones: no decision. Ties are reported, not
broken.

## team-human-in-the-loop

**Problem.** An on-call agent proposes a rollback for a checkout outage. The deploy step
must not run until a person approves, and must not run at all if the person rejects.

**Run.** SEQUENTIAL with a `MemoryCheckpointer`. The on-call member returns
`awaiting_approval`; the run stops with `status: awaiting_approval`. A person decides;
the run resumes with `approval_decision`. The simulated deploy executes only the exact
command the person approved.

**Checks.** The run paused; nothing executed while waiting; the proposal is word for word the
rollback of the bad release and nothing more; after approval exactly the approved command ran once.

**Control.** A rejected mitigation never runs and the run is reported as not successful.
