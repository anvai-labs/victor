# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Bind one exact prompt candidate to an agent, and see what its requests carry.

A comparison of two prompts is only evidence when each arm sent the text it is
named after. Two things make that checkable here:

- :func:`bind_section` replaces one section of the live system prompt and proves
  the replacement, so a section the provider's prompt does not have fails before
  a request is made.
- :class:`ServedPromptObserver` reads the messages of every request the agent
  sends. What it reports was seen in a request; nothing is inferred from the
  configuration.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from victor.agent.optimization_injector import BASELINE_CANDIDATE_HASH

#: Status of a binding whose candidate was found, alone and once, in the requests.
BINDING_SERVED = "served"
#: Status of a binding that no request showed to be served as intended.
BINDING_NOT_SERVED = "bound, not served"
#: Status of a binding when the agent never sent a request.
BINDING_NO_REQUEST = "no request"


def shipped_section_text(section_name: str) -> str:
    """Return the shipped text of a prompt section, or an empty string."""
    from victor.agent.prompt_section_registry import get_section_registry

    section = get_section_registry().get(section_name)
    return section.default_text.strip() if section is not None else ""


def _sections_in(prompt: str) -> List[str]:
    from victor.agent.prompt_section_registry import get_section_registry

    return sorted(
        section.name
        for section in get_section_registry().get_all()
        if section.default_text.strip() and section.default_text.strip() in prompt
    )


def _placement_problem(prompt: str, text: str, shipped: str) -> Optional[str]:
    """Say what is wrong with how a section sits in ``prompt``, or None."""
    copies = prompt.count(text)
    if copies != 1:
        return f"the bound text appears {copies} times"
    # A candidate usually extends the shipped text, so look outside the candidate.
    if text != shipped and shipped and shipped in prompt.replace(text, ""):
        return "the shipped text is still there as well"
    return None


def bind_section(
    agent: Any, *, section_name: str, prompt_candidate_hash: str, provider: str
) -> Dict[str, Any]:
    """Make an agent serve one exact candidate, and prove that its prompt does.

    Works with prompt optimization off: the candidate is read, and no learner,
    evolution or sampling is started. While it is bound every other section is
    the shipped text.

    Args:
        agent: The orchestrator whose system prompt is changed
        section_name: Prompt section, by canonical name
        prompt_candidate_hash: Exact candidate, or the baseline sentinel
        provider: Provider whose stored candidate is preferred

    Returns:
        The payload now in the system prompt

    Raises:
        ValueError: If the section or candidate is unknown, or the section is not
            in this agent's system prompt. The agent is left unbound.
        RuntimeError: If the agent has no injector to bind to
    """
    from victor.agent.prompt_section_registry import get_section_registry

    injector = getattr(agent, "_optimization_injector", None)
    if injector is None or not hasattr(injector, "bind_prompt_candidate"):
        raise RuntimeError(
            "Binding a prompt candidate needs an agent with an optimization injector"
        )

    section = get_section_registry().get(section_name)
    if section is None:
        raise ValueError(f"Unknown prompt section '{section_name}'")
    if section.name != section_name:
        # Results are recorded under the name given, and candidates under this one.
        raise ValueError(f"Prompt section '{section_name}' is recorded as {section.name}; use that")

    prompt = getattr(agent, "_system_prompt", "") or ""
    shipped = section.default_text.strip()
    present = [shipped] if shipped else []
    present += [
        str(payload["text"]).strip()
        for payload in injector.resolved_candidates()
        if payload.get("section_name") == section.name
    ]
    if not any(text in prompt for text in present):
        raise ValueError(
            f"Prompt section {section.name} is not in the system prompt sent to "
            f"{provider or 'this provider'}, so a candidate for it would never be served. "
            f"Sections it has: {', '.join(_sections_in(prompt)) or 'none'}"
        )

    injector.bind_prompt_candidate(
        section_name=section.name,
        prompt_candidate_hash=prompt_candidate_hash,
        provider=provider,
        strict=True,
    )
    try:
        payload = injector.get_bound_payload(section.name)
        text = str((payload or {}).get("text") or "").strip()
        if payload is None or not text:
            raise ValueError(f"Prompt candidate {prompt_candidate_hash} has no text")
        if prompt_candidate_hash != BASELINE_CANDIDATE_HASH:
            _check_text_matches_hash(str(payload["text"]), prompt_candidate_hash)
        _rebuild_system_prompt(agent)
        problem = _placement_problem(agent._system_prompt or "", text, shipped)
        if problem:
            raise ValueError(
                f"Prompt candidate {prompt_candidate_hash} for {section.name} cannot be "
                f"measured: {problem} in the system prompt"
            )
        return payload
    except Exception:
        unbind_sections(agent)
        raise


def _check_text_matches_hash(text: str, prompt_candidate_hash: str) -> None:
    """Refuse a stored text that was changed after it was given its hash."""
    from victor.framework.rl.learners.candidate import prompt_text_hash

    actual = prompt_text_hash(text)
    if actual != prompt_candidate_hash:
        raise ValueError(
            f"The stored text of prompt candidate {prompt_candidate_hash} has hash {actual}: "
            "it was edited after it was stored, so a result would name the wrong text"
        )


def unbind_sections(agent: Any) -> None:
    """Drop every binding of an agent and restore its unbound system prompt."""
    agent._optimization_injector.clear_prompt_bindings()
    _rebuild_system_prompt(agent)


def _rebuild_system_prompt(agent: Any) -> None:
    agent.prompt_builder.reset_evolved_content()
    agent.refresh_system_prompt()


class ServedPromptObserver:
    """Records which prompt candidates the requests of one agent carried."""

    def __init__(self, injector: Any, binding: Optional[Dict[str, Any]] = None) -> None:
        """Watch for the injector's candidates and, if given, one bound payload."""
        self._injector = injector
        self._binding = binding
        self.reset()

    def reset(self) -> None:
        """Start a new record, for the next task."""
        self._served: Dict[tuple, Dict[str, Any]] = {}
        self._requests = 0
        self._carried = 0
        self._auxiliary = 0
        self._problems: List[str] = []
        self.failed_requests = 0

    def observe(self, messages: Iterable[Any]) -> None:
        """Record one request. Tool output and replies are not prompt text."""
        messages = list(messages)
        prompt = "\n\n".join(
            str(getattr(message, "content", "") or "")
            for message in messages
            if getattr(message, "role", "") in {"system", "user"}
        )
        self._requests += 1
        text = str(self._binding["text"]).strip() if self._binding else ""
        # A resolved parent of the bound text is part of it, and was not sent by itself.
        for payload in self._injector.candidates_in(prompt.replace(text, "\0") if text else prompt):
            self._note_served(payload)
        if self._binding is None:
            return

        shipped = shipped_section_text(str(self._binding["section_name"]))
        if text not in prompt and not (shipped and shipped in prompt):
            if not any(getattr(message, "role", "") == "system" for message in messages):
                # Planning asks for a summary in one message, without the agent's prompt.
                self._auxiliary += 1
                return
            problem: Optional[str] = "a request had neither the bound nor the shipped text"
        else:
            problem = _placement_problem(prompt, text, shipped)
        if problem is None:
            self._carried += 1
            self._note_served(self._binding)
        elif problem not in self._problems:
            self._problems.append(problem)

    def request_failed(self) -> None:
        """Record that the provider gave no answer to a request."""
        self.failed_requests += 1

    def _note_served(self, payload: Dict[str, Any]) -> None:
        section = payload.get("section_name")
        candidate_hash = payload.get("prompt_candidate_hash")
        self._served.setdefault(
            (section, payload.get("provider"), candidate_hash),
            {
                "provider": payload.get("provider"),
                "prompt_candidate_hash": candidate_hash,
                "section_name": section,
                "prompt_section_name": section,
                "strategy_name": payload.get("strategy_name"),
                "source": payload.get("source"),
            },
        )

    def served_identities(self) -> List[Dict[str, Any]]:
        """List the candidates seen in a request."""
        return [dict(identity) for identity in self._served.values()]

    def binding_report(self) -> Optional[Dict[str, Any]]:
        """Report whether the bound candidate was served, or None without a binding."""
        if self._binding is None:
            return None
        if not self._requests:
            status, reason = BINDING_NO_REQUEST, "the agent sent no request"
        elif self._problems:
            status, reason = BINDING_NOT_SERVED, "; ".join(self._problems)
        elif not self._carried:
            status, reason = BINDING_NOT_SERVED, "no request carried the bound text"
        else:
            status, reason = BINDING_SERVED, ""
        return {
            "section_name": self._binding["section_name"],
            "prompt_candidate_hash": self._binding["prompt_candidate_hash"],
            "status": status,
            "reason": reason,
            "requests": self._requests,
            "requests_with_candidate": self._carried,
            "auxiliary_requests": self._auxiliary,
        }
