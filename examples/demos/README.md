# Demo templates

Twenty runnable, self-checking demos: one single-agent problem per domain and one per
`TeamFormation`, plus the ensemble vote variant and a human-in-the-loop gate.

```bash
python -m examples.demos list                      # the catalogue
python -m examples.demos run                       # scripted: no key, no model
python -m examples.demos run --live --runs 3       # against the model
python -m examples.demos run team-pipeline --live  # a subset
```

`--transport` chooses how team members reach the model: `direct` (default) calls the
selected endpoint over HTTPS with thinking disabled, because reasoning counts against the
reply budget;
`victor` uses Victor's own provider transport. Single-agent demos always run the full
framework runtime.

Every demo ships a synthetic world, a run on the real runtime or coordinator, an
independent oracle and a negative control. Exit code 0 means every run and control
passed, 1 that one failed, and 3 that a provider, time or harness error left no verdict.
Each finished run is added to `build/demos/runs.jsonl`; `evidence.json` describes the
last sweep and says whether it finished. Live demos that run model-written code need `bwrap`;
without it they end as `ERROR` unless you pass `--allow-unsandboxed-code`.
Pass rates recorded before the oracles were corrected in December 2026 are not comparable with
new ones; compare runs only when their `prompt_hash` and `commit` match.

Layout: `harness/` (model route, members, agents, guarded execution, the run loop and
`world.py`), `single/` (single-agent demos), `teams/` (formation demos). Start from
`harness/runner.py` for the demo contract and `harness/team.py` for a member.

The published guide is [`docs/demos`](../../docs/demos/index.md).
