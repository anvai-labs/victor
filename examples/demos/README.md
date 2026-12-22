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
selected endpoint over HTTPS with thinking disabled, because Victor's Z.AI provider can
enable thinking but not disable it and reasoning counts against the reply budget;
`victor` uses Victor's own provider transport. Single-agent demos always run the full
framework runtime.

Every demo ships a synthetic world, a run on the real runtime or coordinator, an
independent oracle and a negative control. Exit code 0 means every run and control
passed; evidence lands in `build/demos/evidence.json`.

Layout: `harness/` (model route, members, agents, guarded execution, the run loop and
`world.py`), `single/` (single-agent demos), `teams/` (formation demos). Start from
`harness/runner.py` for the demo contract and `harness/team.py` for a member.

The published guide is [`docs/demos`](../../docs/demos/index.md).
