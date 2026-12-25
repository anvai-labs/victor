# Victor Vision

Victor exists to be the open-source framework for building agentic systems that are:

- provider-flexible
- workflow-capable
- observable
- extensible through stable contracts
- usable in both local-first and cloud-backed environments

## Who It Is For

- Developers building code, research, DevOps, RAG, and domain-specific agent systems.
- Teams that need more than a chat interface: CLI, TUI, API, workflows, benchmarks, and extension points.
- Operators who care about runtime visibility, guardrails, and deployment choice.

## What Victor Is Not

- Not just a consumer-facing assistant shell.
- Not a single-provider abstraction with shallow orchestration.
- Not a hosted control plane today.
- Not a substitute for execution rigor; benchmark claims and observability need to stay evidence-backed.

## Strategic Direction

### 0-3 Months

- Make the runtime easier to trust.
- Reduce concentration in orchestration, API, workflow, and vertical-integration hotspots.
- Keep roadmap governance and technical debt tracking current.

### 3-6 Months

- Make extension authoring cleaner through contract-first contracts and clearer framework boundaries.
- Productize observability beyond the current EventBridge and prototype dashboard surfaces.
- Turn benchmark infrastructure into published evidence.

### 6-12 Months

- Become the default open-source platform layer for typed, multi-provider, multi-surface agent systems.
- Grow an ecosystem of external verticals, reusable workflows, and operations-ready deployment patterns.

## Core Principles

1. Contracts before coupling.
2. Async-first runtime boundaries.
3. Local-first by default, cloud when useful.
4. Evidence over aspiration.
5. Fewer but clearer public surfaces.
6. Extensibility must not compromise reliability.

For agent service, one framework should support standalone local use and
verified hosted access without treating one as a fallback for the other. Web,
IDE and automation should share an execution and authorization contract, not
separate coordinators. A reconnected UI observes recorded work; it does not
manufacture continuity or replay an uncertain effect. See the
[FEP-0039 session design decisions](feps/fep-0039-unified-agent-service-api.md#recommended-session-decisions)
and the [delivery roadmap](docs/roadmap.md#shared-agent-service-delivery-plan).
This is product direction, not a hosted availability or release claim.

## Near-Term Product Bets

1. Runtime trust: safer async boundaries, cleaner secrets handling, and smaller operational hotspots.
2. SDK clarity: a cleaner external vertical and capability story with fewer implicit framework contracts.
3. Proof, not posture: published benchmarks, clearer onboarding, and more honest observability narratives.
4. Durable code memory: drive the agent from a correlated code graph + embedding backend (one entity =
   row + node + vector) so it is less LLM-dependent and remembers structure and relationships across
   sessions — embedded locally, and multi-tenant as a service. See
   [ProximaDB as the CCG Backend](docs/architecture/proximadb-codegraph-backend.md).
