# Multi-Agent Teams

Create a team through the public `Agent.create_team` factory. `TeamFormation` is an
enum selecting how the team coordinates; it is not a team constructor.

## Quick start

Configure an Ollama server and pull the chosen model before running this example.

```python
import asyncio
from victor.framework import Agent, TeamFormation, TeamMemberSpec

async def main():
    team = await Agent.create_team(
        name="design-review",
        goal="Propose and review a small REST API design",
        provider="ollama",
        model="llama3.1:8b",
        formation=TeamFormation.SEQUENTIAL,
        members=[
            TeamMemberSpec(role="researcher", goal="Find relevant API design practices"),
            TeamMemberSpec(role="reviewer", goal="Review the proposed design for gaps"),
        ],
    )
    result = await team.run()
    print(result.final_output)

asyncio.run(main())
```

## Formations

| Formation | Coordination |
| --- | --- |
| `SEQUENTIAL` | Members run in sequence with shared context |
| `PARALLEL` | Members perform independent work concurrently |
| `HIERARCHICAL` | A supervisor coordinates specialists |
| `PIPELINE` | Each stage supplies input to the next |
| `CONSENSUS` | Members work toward agreement |
| `REFLECTION` | A generator and critic refine a result |

Hierarchical teams coordinate through a supervisor. The factory promotes the first
member when none is explicitly designated. To designate one, use the team member's
`agent_category` field with the corresponding `TeamAgentCategory`; `is_manager`
is a compatibility alias. The shared coordinator validates formation requirements.

A reflection team runs up to its configured rounds and returns its latest candidate,
reporting whether the critic was satisfied in the result metadata (`satisfied`). A
generator run that reports failure stops the reflection with a failed result; its
partial output is never critiqued or accepted. A critic run that reports failure is not
a critique: with `reflection_verdict_format: json` it fails the team, while the legacy
format records the round as not satisfied. Coding-plan reflection steps always use JSON
verdicts and additionally require the critic's acceptance (see the CLI reference).

A failed `TeamResult` always explains itself in `error`. In order of precedence: a
violated team limit (budget, run limit or deadline), a conversation or ensemble failure
reason (for example "Conversation ended at max_turns without completion"), the first
failed member as `member_id: error` (every failed member for `PARALLEL`), or "Consensus
was not achieved". Conversation formations (`GROUP_CHAT`, `DEBATE`, `HANDOFF`) and
ensembles return an empty `final_output` when they fail; the transcript remains in the
member results. Other formations keep their documented partial output on failure: the
successful sequential stages, or the `PARALLEL` member-failure summary.

## Team configuration

`Agent.create_team` takes `name`, `goal`, and a list of `TeamMemberSpec` objects.
Optional factory arguments include `total_tool_budget`, `max_iterations`,
`timeout_seconds`, and `shared_context`. A member specifies its role and goal;
optional fields include name, tool budget, priority, expertise, and backstory.

Team limits are enforced for every formation, not advisory:

- `total_tool_budget` bounds tool calls across all member runs. Each run is granted
  at most its own `tool_budget`, reduced to what remains, and unused calls are
  returned when it finishes. A run that would get no calls is refused. A run that
  does not report an integer `tool_calls_used` (or raises, or is cancelled) is charged
  its full grant. A member that reports more calls than it was granted makes the team
  fail.
- `max_iterations` bounds the number of member runs in one team execution (a
  hierarchical supervisor plans and synthesizes, so it can run twice).
- `timeout_seconds` is a deadline for the whole team. On expiry, running members are
  cancelled and the team fails without partial output.

A refused or over-budget run fails the team even when a formation otherwise accepts
partial success. `total_tool_budget` and `max_iterations` must be positive integers and
`timeout_seconds` a positive number; otherwise running the team raises `ValueError`
before any member starts (a workflow team step reports it as a step failure). These
limits apply to `TeamConfig` runs (`AgentTeam.run`, workflow team nodes and planner
teams); a coordinator driven directly through `execute_task` has no config and is
unchanged.

`await team.run()` executes the configured goal and returns a `TeamResult`, including
`final_output`. For an existing vertical's named team use the separate named-team API
on a configured agent; do not pass an `AgentTeam` object to `Agent.run_team`.

## Events and workflow integration

Application-facing agent streams use [framework events](../reference/api/python-api.md).
Runtime instrumentation uses asynchronous [topic subscriptions](observability/event-bus.md).
Team workflow nodes execute through the same compiled graph engine as other node types;
see [workflow syntax](../user-guide/yaml_workflow_syntax.md).

The [team architecture diagram](../architecture.md#multi-agent-teams) shows the runtime
boundary. Earlier low-level examples are preserved in [page history](https://github.com/anvai-labs/victor/commits/develop/docs/guides/MULTI_AGENT_TEAMS.md).
