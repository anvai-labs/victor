"""The recorded turn decisions the shared core has to reproduce (FEP-0052 phase 1).

``decisions.json`` is a JSON array with one decision per line, so a diff shows what changed: what the decision was given (the remembered
state, the turn's observation and the thresholds) and what it answered. The rows come from
two places:

- ``parity`` rows are every decision of the parity battery
  (``tests/integration/streaming``), the scripted conversations both loop executors have to
  handle the same way. Rows with the same inputs are stored once and list their keys.
- ``seeded`` rows are trajectories through one live controller each, chosen so that every
  stop and every nudge the policy can answer with appears. Some follow a fixed script (the
  same answer three times, five turns of reading, a search that keeps finding the same
  files); the rest are drawn from a seeded generator over the kinds of turn a run contains.

To record both kinds from the implementation as it is now, then look at the diff before
committing it::

    VICTOR_RECORD_TURN_DECISIONS=$(mktemp -d) python -m pytest -q \\
        tests/integration/streaming/test_turn_decision_corpus.py \\
        tests/unit/agent/test_turn_decision_fixtures.py

Recording replaces every row of a kind that was recorded; the other kind is kept.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from victor.agent.action_authorizer import ActionIntent
from victor.agent.search_novelty import NoveltyConfig, SearchNoveltyTracker
from victor.agent.turn_policy import (
    ContentRepetitionDetector,
    NudgePolicy,
    PlateauDetector,
    SpinDetector,
    SpinDetectorConfig,
    TurnConfig,
    TurnDecision,
    TurnEvaluationController,
    TurnObservation,
    config_to_json,
    decision_to_json,
    observation_to_json,
)

CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "turn_decision" / "decisions.json"
SCHEMA = "victor.turn.decision.v1"
RECORD_VARIABLE = "VICTOR_RECORD_TURN_DECISIONS"

#: What a row is compared on: what the decision was given, and what it answered and logged.
COMPARED = ("state", "observation", "config", "spin_recorded", "next_state", "decision", "log")

SEED = 20261223
RANDOM_TRAJECTORIES = 28

_DECISION_LOGGER = "victor.agent.turn_policy"
_VOCABULARY = (
    "find the function that parses the config and follow where its result is stored "
    "then check the caller handles an empty list before the loop starts again "
    "because a missing value used to raise until the guard was added last week "
    "which is why the old test still passes without touching the network"
).split()
_FILES = [f"src/module_{index}.py" for index in range(6)]
_SEARCH_TOOLS = ["code_search", "semantic_code_search", "search"]
_INTENTS = [None, ActionIntent.READ_ONLY, None, ActionIntent.WRITE_ALLOWED]
_MAX_ITERATIONS = [4, 8, 20]


@dataclass(frozen=True)
class Corpus:
    configs: Dict[str, Dict[str, Any]]
    parity: List[Dict[str, Any]]
    seeded: List[Dict[str, Any]]

    @property
    def rows(self) -> List[Dict[str, Any]]:
        return [*self.parity, *self.seeded]


class _Capture(logging.Handler):
    """Every line the decision logs while one turn is decided."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.lines: List[List[str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append([record.levelname.lower(), record.getMessage()])


class TurnRecording:
    """One decision of a live controller, written down around the call that makes it."""

    def __init__(
        self,
        controller: TurnEvaluationController,
        observation: TurnObservation,
        *,
        record_spin: bool = True,
    ) -> None:
        self._controller = controller
        self._observation = observation
        self._record_spin = record_spin
        self._row: Dict[str, Any] = {}

    def decide(self, evaluate: Any = None) -> TurnDecision:
        """Decide with ``evaluate`` (the class's method unless given) and record it.

        ``evaluate`` is the plain function, not bound to the controller, so a caller that has
        replaced the method on the class can hand in the original one.
        """
        controller = self._controller
        decide_with = evaluate or type(controller).evaluate
        target = logging.getLogger(_DECISION_LOGGER)
        capture = _Capture()
        level = target.level
        target.setLevel(logging.DEBUG)
        target.addHandler(capture)
        try:
            state = controller.snapshot().model_dump(mode="json")
            config = config_to_json(TurnConfig.of(controller))
            decision = decide_with(controller, self._observation, record_spin=self._record_spin)
        finally:
            target.removeHandler(capture)
            target.setLevel(level)
        self._row = {
            "config": config,
            "state": state,
            "observation": observation_to_json(self._observation),
            "spin_recorded": not self._record_spin,
            "next_state": controller.snapshot().model_dump(mode="json"),
            "decision": decision_to_json(decision),
            "log": capture.lines,
        }
        # A row is compared after a trip through a file, so it has to survive one unchanged.
        if json.loads(json.dumps(self._row)) != self._row:
            raise ValueError("a turn decision does not survive a JSON round trip")
        return decision

    @property
    def row(self) -> Dict[str, Any]:
        return self._row


def record_turn(
    controller: TurnEvaluationController,
    observation: TurnObservation,
    *,
    record_spin: bool = True,
) -> Dict[str, Any]:
    """Let the live ``controller`` decide one turn and return the row that records it."""
    recording = TurnRecording(controller, observation, record_spin=record_spin)
    recording.decide()
    return recording.row


def controller_with(config: TurnConfig) -> TurnEvaluationController:
    """A controller that decides with ``config`` and remembers nothing yet."""
    return TurnEvaluationController(
        spin_detector=SpinDetector(config=SpinDetectorConfig(**config.spin.model_dump())),
        nudge_policy=NudgePolicy(SpinDetectorConfig(**config.nudge.model_dump())),
        content_repetition=ContentRepetitionDetector(
            min_content_len=config.repetition.min_content_len, history=config.repetition.history
        ),
        plateau=PlateauDetector(
            window=config.plateau.window,
            tolerance=config.plateau.tolerance,
            ceiling=config.plateau.ceiling,
        ),
        search_novelty=SearchNoveltyTracker(config=NoveltyConfig(**config.novelty.model_dump())),
        enable_budget_warning=config.enable_budget_warning,
        enable_plateau_nudge=config.enable_plateau_nudge,
        enable_search_novelty=config.enable_search_novelty,
        min_iterations_before_force_complete=config.min_iterations_before_force_complete,
        enable_fulfillment_complete=config.enable_fulfillment_complete,
        fulfillment_summary_min_chars=config.fulfillment_summary_min_chars,
        fulfillment_min_findings=config.fulfillment_min_findings,
        min_iterations_before_fulfillment=config.min_iterations_before_fulfillment,
    )


# ---- trajectories -----------------------------------------------------------------------


def _config_variants() -> List[TurnConfig]:
    """The default thresholds, then each group of them changed on its own."""
    default = TurnConfig().model_dump()
    groups: List[Dict[str, Any]] = [
        {},
        {"enable_budget_warning": False, "enable_plateau_nudge": False},
        {"enable_search_novelty": False, "enable_fulfillment_complete": False},
        {
            "fulfillment_summary_min_chars": 40,
            "min_iterations_before_fulfillment": 1,
            "fulfillment_min_findings": 1,
        },
        {
            "novelty": {
                "novelty_ratio_threshold": 0.6,
                "consecutive_low_novelty_limit": 1,
                "nudge_after_low_novelty": 1,
                "min_search_turns": 0,
            }
        },
        {
            "spin": {
                "max_no_tool_turns": 4,
                "repetition_threshold": 2,
                "read_only_escalation_threshold": 3,
                "max_consecutive_all_blocked": 2,
            }
        },
        {"repetition": {"min_content_len": 0, "history": 3}},
    ]
    return [TurnConfig.model_validate({**default, **group}) for group in groups]


def _search(rng: random.Random, files: Sequence[str], tool: Optional[str] = None) -> Dict[str, Any]:
    return {
        "tool_name": tool or rng.choice(_SEARCH_TOOLS),
        "success": True,
        "result_items": [{"path": file, "line": rng.randint(1, 200)} for file in files],
    }


def _observe(
    rng: random.Random, step: Dict[str, Any], previous: Dict[str, Any], intent: Any
) -> TurnObservation:
    """The observation of one step of a trajectory."""
    kind = "read" if step["kind"] == "repeat_calls" else step["kind"]
    results: List[Dict[str, Any]] = []
    names: Set[str] = set()
    words: List[str] = []
    seen = previous["seen"]
    if kind == "answer":
        words = rng.sample(_VOCABULARY, step.get("words", 24))
    elif kind == "repeat":
        words = list(previous["words"])
    elif kind == "overlap":
        kept, fresh = step["keep"], step["new"]
        words = previous["words"][:kept] + rng.sample(
            [word for word in _VOCABULARY if word not in previous["words"]], fresh
        )
    elif kind == "short":
        words = rng.choice(["", "Done.", "ok"]).split()
    elif kind in {"read", "failed"}:
        names = {"read"}
        results = [{"tool_name": "read", "success": kind == "read", "output": "file body"}]
    elif kind == "grep":
        names = {"grep"}
        results = [_search(rng, rng.sample(_FILES, rng.randint(1, 4)), "grep")]
    elif kind == "search":
        pool = [file for file in _FILES if file not in seen] if step.get("fresh") else sorted(seen)
        pool = pool or _FILES
        results = [_search(rng, rng.sample(pool, rng.randint(1, min(3, len(pool)))))]
        names = {results[0]["tool_name"]}
    elif kind == "search_and_edit":
        pool = sorted(seen) or _FILES
        results = [_search(rng, rng.sample(pool, rng.randint(1, min(3, len(pool)))))]
        results.append({"tool_name": "edit", "success": True})
        names = {"edit", results[0]["tool_name"]}
    elif kind == "edit":
        names = {"edit"}
        results = [{"tool_name": "edit", "success": True}]
    elif kind == "blocked":
        names = set(rng.sample(["read", "grep", "code_search", "edit"], rng.randint(1, 3)))
        results = [{"tool_name": name, "success": False} for name in sorted(names)]
    signatures = None
    if names:
        # A run that repeats its last calls exactly is a repetition loop.
        again = step["kind"] == "repeat_calls" or (previous["signatures"] and rng.random() < 0.25)
        signatures = (
            set(previous["signatures"])
            if again
            else {f"{name}:{rng.randint(0, 99)}" for name in names}
        )
    productive = kind not in {"answer", "repeat", "overlap", "short", "failed", "blocked"}
    return TurnObservation(
        content=" ".join(words) + "." if words else "",
        productive_count=int(productive),
        has_tool_calls=bool(names),
        all_blocked=kind == "blocked",
        tool_names=names,
        tool_count=len(names),
        tool_signatures=signatures,
        iteration=previous["iteration"],
        max_iterations=previous["max_iterations"],
        intent=intent,
        tool_results=results,
    )


def _seen_files(results: Sequence[Mapping[str, Any]]) -> Set[str]:
    return {
        str(item.get("path"))
        for result in results
        for item in result.get("result_items") or []
        if isinstance(item, dict) and item.get("path")
    }


def _after(previous: Dict[str, Any], observation: TurnObservation) -> Dict[str, Any]:
    return {
        "words": observation.content.rstrip(".").split(),
        "signatures": observation.tool_signatures,
        "seen": previous["seen"] | _seen_files(observation.tool_results or []),
        "iteration": previous["iteration"] + 1,
        "max_iterations": previous["max_iterations"],
    }


def _scripts() -> List[tuple[TurnConfig, str, List[Dict[str, Any]], Any]]:
    """Runs that walk into each situation the policy answers to."""
    default = TurnConfig()
    eager = TurnConfig.model_validate(
        {
            "fulfillment_summary_min_chars": 120,
            "novelty": {
                "novelty_ratio_threshold": 0.34,
                "consecutive_low_novelty_limit": 3,
                "nudge_after_low_novelty": 2,
                "min_search_turns": 1,
            },
        }
    )
    same = {"kind": "search", "fresh": False}
    return [
        (
            default,
            # Short enough that the second answer is not already a near-duplicate.
            "the same short answer three times",
            [{"kind": "answer", "words": 6}, {"kind": "repeat"}, {"kind": "repeat"}],
            None,
        ),
        (
            default,
            "a near-duplicate answer",
            [{"kind": "answer"}, {"kind": "overlap", "keep": 22, "new": 1}],
            None,
        ),
        (
            default,
            "overlapping answers",
            [
                {"kind": "answer"},
                {"kind": "overlap", "keep": 16, "new": 6},
                {"kind": "overlap", "keep": 16, "new": 6},
            ],
            None,
        ),
        (
            default,
            "a search that keeps finding the same files",
            [{"kind": "search", "fresh": True}, same, same, same, same, same],
            None,
        ),
        (
            eager,
            "enough findings and an answer",
            [
                {"kind": "answer"},
                {"kind": "search", "fresh": True},
                {"kind": "search", "fresh": True},
                same,
            ],
            None,
        ),
        (default, "five turns of reading", [{"kind": "read"}] * 5, None),
        (
            default,
            "five turns of reading when edits were asked for",
            [{"kind": "read"}] * 5,
            ActionIntent.WRITE_ALLOWED,
        ),
        (default, "every call blocked", [{"kind": "blocked"}] * 4, None),
        (default, "answers without tools", [{"kind": "answer"}] * 3, None),
        (default, "tools that fail", [{"kind": "failed"}] * 3, None),
        (
            default,
            "a search that starts editing",
            [{"kind": "search", "fresh": True}, same, same, same, {"kind": "search_and_edit"}],
            None,
        ),
        (
            default,
            "the same calls again and again",
            [
                {"kind": "read"},
                {"kind": "repeat_calls"},
                {"kind": "repeat_calls"},
                {"kind": "repeat_calls"},
            ],
            None,
        ),
    ]


def _random_steps(rng: random.Random) -> List[Dict[str, Any]]:
    kinds = [
        "answer",
        "answer",
        "short",
        "repeat",
        "read",
        "read",
        "grep",
        "search",
        "search",
        "search",
        "edit",
        "blocked",
        "failed",
    ]
    steps: List[Dict[str, Any]] = []
    for _ in range(rng.randint(1, 6)):
        # A run that is reading or searching keeps doing so: that is how runs saturate.
        if steps and steps[-1]["kind"] in {"read", "search"} and rng.random() < 0.6:
            steps.append({"kind": steps[-1]["kind"]})
        else:
            step: Dict[str, Any] = {"kind": rng.choice(kinds)}
            if step["kind"] == "search":
                step["fresh"] = rng.random() < 0.3
            steps.append(step)
    return steps


def seeded_rows() -> List[Dict[str, Any]]:
    """One row per turn of each scripted run and each seeded random run."""
    rng = random.Random(SEED)
    runs: List[tuple[TurnConfig, str, List[Dict[str, Any]], Any, int]] = [
        (config, name, steps, intent, 8) for config, name, steps, intent in _scripts()
    ]
    variants = _config_variants()
    for index in range(RANDOM_TRAJECTORIES):
        runs.append(
            (
                variants[index % len(variants)],
                "random",
                _random_steps(rng),
                None,
                _MAX_ITERATIONS[index % len(_MAX_ITERATIONS)],
            )
        )
    rows: List[Dict[str, Any]] = []
    for index, (config, name, steps, intent, max_iterations) in enumerate(runs):
        controller = controller_with(config)
        previous: Dict[str, Any] = {
            "words": [],
            "signatures": None,
            "seen": set(),
            "iteration": 1,
            "max_iterations": max_iterations,
        }
        for step in steps:
            observation = _observe(rng, step, previous, intent or rng.choice(_INTENTS))
            # Half the runs decide the loop's way: the spin history is fed first.
            loop_way = index % 2 == 0
            if loop_way:
                controller.spin_detector.record_turn(
                    has_tool_calls=observation.has_tool_calls,
                    all_blocked=observation.all_blocked,
                    tool_names=observation.tool_names,
                    tool_count=observation.tool_count,
                    tool_signatures=observation.tool_signatures,
                )
            row = record_turn(controller, observation, record_spin=not loop_way)
            row.update(
                {"kind": "seeded", "trajectory": index, "name": name, "turn": previous["iteration"]}
            )
            rows.append(row)
            if row["decision"]["stop"]:
                break
            previous = _after(previous, observation)
    return rows


# ---- the file ---------------------------------------------------------------------------


def same_inputs(row: Mapping[str, Any]) -> str:
    """Key that is equal for two rows only when the decision was given the same things."""
    return json.dumps(
        [row["state"], row["observation"], row["config"], row["spin_recorded"]],
        sort_keys=True,
    )


def parity_rows(cases: Sequence[Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    """The battery's rows, one per distinct input: every executor, mode and turn that made it."""
    merged: Dict[str, Dict[str, Any]] = {}
    for rows in cases:
        for row in rows:
            key = same_inputs(row)
            if key not in merged:
                merged[key] = {**row, "kind": "parity", "keys": []}
            merged[key]["keys"].append(row["key"])
    return [merged[key] for key in sorted(merged)]


def read_corpus(path: Path = CORPUS) -> Corpus:
    """The corpus, with each row's thresholds filled in from the table."""
    configs: Dict[str, Dict[str, Any]] = {}
    kinds: Dict[str, List[Dict[str, Any]]] = {"parity": [], "seeded": []}
    lines = path.read_text(encoding="utf-8").splitlines()
    if lines[0] != "[" or lines[-1] != "]":
        raise ValueError(f"{path}: not a turn decision corpus")
    if json.loads(lines[1].rstrip(",")) != {"kind": "header", "schema": SCHEMA}:
        raise ValueError(f"{path}: not a {SCHEMA} turn decision corpus")
    for line in lines[2:-1]:
        record = json.loads(line.rstrip(","))
        if record["kind"] == "config":
            configs[record["id"]] = record["config"]
        elif record["kind"] in kinds:
            record["config"] = configs[record["config"]]
            kinds[record["kind"]].append(record)
        else:
            raise ValueError(f"{path}: unknown line kind {record['kind']!r}")
    return Corpus(configs=configs, parity=kinds["parity"], seeded=kinds["seeded"])


def write_corpus(
    path: Path,
    parity: Sequence[Mapping[str, Any]],
    seeded: Sequence[Mapping[str, Any]],
) -> None:
    """Write the corpus as a JSON array with one record per line, so a diff shows what
    changed. Each distinct set of thresholds is stored once, under an id."""
    configs: Dict[str, str] = {}

    def stored(row: Mapping[str, Any]) -> Dict[str, Any]:
        key = json.dumps(row["config"], sort_keys=True)
        configs.setdefault(key, f"c{len(configs)}")
        line = {name: value for name, value in row.items() if name != "config"}
        return {**line, "config": configs[key]}

    parity_lines = [stored(row) for row in parity]
    seeded_lines = [stored(row) for row in seeded]
    lines: List[str] = ["[", json.dumps({"kind": "header", "schema": SCHEMA}) + ","]
    lines += [
        json.dumps({"kind": "config", "id": identifier, "config": json.loads(key)}, sort_keys=True)
        + ","
        for key, identifier in configs.items()
    ]
    for line in parity_lines + seeded_lines:
        lines.append(json.dumps(line, sort_keys=True) + ",")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("]")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def row_name(row: Mapping[str, Any]) -> str:
    if row.get("kind") == "parity":
        return f"parity {row['keys'][0]} (+{len(row['keys']) - 1} more)"
    return f"seeded run {row['trajectory']} ({row['name']}) turn {row['turn']}"
