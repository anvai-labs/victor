# CLI Command Reference

Complete reference for all Victor CLI commands.

## Quick Reference

| Command | Description |
|---------|-------------|
| `victor` | Start interactive CLI chat mode |
| `victor chat` | Start CLI chat mode |
| `victor init` | Initialize Victor in current directory |
| `victor serve` | Start HTTP API server |
| `victor mcp` | Run as MCP server |
| `victor keys` | Manage API keys |
| `victor provider list` | List available providers |
| `victor capabilities` | Inspect shared tools, teams, workflows, and recommendations |
| `victor profiles` | Manage provider profiles |
| `victor tools` | Manage and list tools |
| `victor models` | Manage Ollama models |
| `victor config` | View/edit configuration |
| `victor graph query` | Code-graph retrieval |
| `victor benchmark` | Run benchmarks |
| `victor workflow` | Workflow management |
| `victor workflow run` | Run workflows |
| `victor session` | Session management |
| `victor vertical` | Vertical package management |

---

## Independent review

See the [evidence board operator guide](evidence-board.md) for provider selection,
packet format, decision rules, limitations and reproducible smoke tests.
`victor review pr` and `victor review diff` run a change-review team;
`victor review board` checks independent assessments against supplied sources.
These are different from `victor chat --mode review`.

## Core Commands

### victor (default)

Start Victor in interactive CLI chat mode.

```bash
victor                              # CLI mode with default profile
victor --profile local              # CLI with specific profile
victor --provider anthropic         # CLI with specific provider
victor --mode plan                  # CLI in planning mode
```

**Options:**

| Option | Description |
|--------|-------------|
| `--profile, -p` | Use a saved profile |
| `--provider` | Override provider |
| `--model, -m` | Override model |
| `--mode` | Agent mode: build, plan, review, delegate, explore |
| `--airgapped` | Enable air-gapped mode (local only) |
| `--version` | Show version |
| `--help` | Show help |

---

### victor chat

Start an interactive chat session in CLI mode.

```bash
victor chat                         # Default provider/model
victor chat --provider anthropic --model claude-sonnet-4-5
victor chat --stream                # Enable streaming (default)
victor chat --mode plan             # Analysis with sandbox-only editing
victor chat --planning "Review src" # Generate and execute a structured plan
victor chat --no-planning           # Disable automatic structured planning
```

**Options:**

| Option | Description |
|--------|-------------|
| `--profile, -p` | Use a saved profile |
| `--provider` | LLM provider (anthropic, openai, ollama, etc.) |
| `--model, -m` | Model name |
| `--coding-plan` | Use the Z.AI coding-plan endpoint. A configured gateway still routes the request. |
| `--lib-mode` | Connect to the provider's own endpoint with its own credential, ignoring a configured gateway, an inherited base URL or the provider-default account. Needs `--provider`. |
| `--planning` / `--no-planning` | Force or disable structured plan execution. Independent of `--mode`: planning does not grant additional tool permissions. If forced plan generation fails, the turn fails instead of switching to direct chat. |
| `--stream/--no-stream` | Enable/disable streaming |
| `--mode` | Agent mode: build, plan, review, delegate, explore |
| `--tool-budget` | Override tool call budget |
| `--resume, -r` | Resume session by ID |
| `--log-level` | Set logging level |

**Coding-plan teams**

An explicit `exec: team` step uses the existing supervisor and worker unless a
formation is specified. These are examples of structured plan steps, not YAML
workflow nodes or new CLI flags:

```json
[
  {"id":"inspect", "type":"research", "desc":"Trace parsing and inspect tests", "exec":"team", "formation":"parallel", "tools":["read","grep"], "tool_calls":8},
  {"id":"fix", "type":"feature", "desc":"Correct EOF handling", "exec":"team", "formation":"pipeline", "tools":["read","edit"], "tool_calls":12, "deps":["inspect"]}
]
```

- `parallel` runs a researcher and a reviewer on the same task with distinct
  assignments. Both must deliver. Use a research or review step with an explicit
  subset of `read`, `ls`, `grep`, `code_search`.
- `pipeline` runs one implementer followed by a read-only reviewer. Use an
  implementation step with inspection tools and `write` or `edit`. The reviewer
  receives up to 8,192 characters of the implementation report as untrusted data.
  A passing review requires `PASS` on its own first line and a rationale. This
  checks delivery, not the truth of the review or whether tests actually passed.

- `reflection` alternates one implementer and one read-only reviewer for up to
  `rounds` (1–3, default 2) rounds. The step must declare its acceptance criteria in
  `exit`. Each round the reviewer returns a strict JSON verdict
  (`{"verdict":"satisfied"|"needs_work","feedback":...}`); its feedback drives the
  next revision. The step completes only when the reviewer accepts within the declared
  rounds. Exhausted rounds, a non-JSON verdict, or a failed member run fail the step
  without output. Acceptance is the reviewer's judgment, not proof that the criteria
  hold.

  ```json
  {"id":"fix", "type":"feature", "desc":"Correct EOF handling", "exec":"team", "formation":"reflection", "rounds":2, "tools":["read","edit"], "tool_calls":12, "exit":["Parser accepts EOF","A regression test covers EOF"]}
  ```

The presets split 2–40 total tool calls between fixed members; reflection divides
them evenly across its rounds (at least two per round).
They require parent-enabled tools, never grant permissions, and run apart from
other steps. Both members must report tool use within budget. A failed review
blocks dependents; it does not roll back edits. Pipeline and reflection workers do not retry
whole chats, and the planner does not repeat a team to repair missing evidence.
Use one formation field (`formation` or `team_formation`), not a custom roster.

**Structured plan checkpoints**

Approving the plan does not approve an `approval` or `checkpoint` step. When
Victor reaches one of these steps, later work waits for a separate decision,
even if the plan omitted a dependency. A refusal or missing decision stops the
plan. The default chat path has no checkpoint handler: it reports failure rather
than reading from stdin or silently approving. This is not a resumable pause.

A Python host can supply `PlanningRuntimeService(..., checkpoint_callback=decide)`.
The async `decide(step, context)` must return `(approved: bool, feedback: str)`
for that specific decision. Bind the decision to the current session, plan and
step. Never derive it from model-generated text or tool output. A handler error
or malformed response is not approval. Tool permissions still apply.

**Operational modes**

| Mode | Intended work | File tools | Shell |
|---|---|---|---|
| `build` | Implement and test changes | Write and edit | Available |
| `plan` | Analyze and draft an implementation plan | Sandbox write and edit | Denied |
| `review` | Report findings with evidence | Sandbox write for notes; no edit | Denied |
| `delegate` | Prepare worker scopes and merge plans | Sandbox write and edit | Denied |
| `explore` | Navigate code and research, including web tools | Sandbox write for notes; no edit | Denied |

For inspection, `git_inspect(operation="status")` lists **staged** paths only,
`diff` shows the staged patch, and `log` shows the last ten commits. There are no
free-form flags or path arguments. This does not enable the mixed `git` tool or
shell. An empty staged diff says nothing about unstaged or untracked files.

Use `SessionConfig(mode="review")` to bind a client and `client.switch_mode("plan")`
to change that client without resetting other sessions. The CLI, embedded browser,
`POST /agents/start` and VS Code agent picker recognize all five modes. The remote
browser transport does not yet carry restrictions and rejects non-Build requests.
Delegate prepares work; selecting it does not launch workers, approve edits or merge.
For teams, distinguish the returned `delegate_follow_up_contract` (data) from
`UnifiedTeamCoordinator.execute_follow_up_contract(contract, step_id=...)` (an
execution request). Inspect the selected task, worker boundaries, validation and
approval requirements before dispatch. Use an explicit step ID; omission can
select the primary step. `execute_follow_up_request` takes a task and context,
not proof of approval. Never feed untrusted model output directly to either API.

The sandbox is `.victor/sandbox/` under the project directory. These are upper
limits: session enablement, task write policies and tool approvals can further
restrict access. Selecting `delegate` does not itself spawn workers, and
`--planning` does not change modes. Workflow stages and budget profiles do not
grant tool permissions.

**Examples:**

```bash
# Start with Claude
victor chat --provider anthropic

# Local model with Ollama
victor chat --provider ollama --model qwen2.5-coder:7b

# Planning mode for research
victor chat --mode plan

# Resume a previous session
victor chat --resume myproj-9Kx7Z2
```

---

### victor init

Initialize Victor in the current directory. Creates `.victor/` directory with configuration files.

```bash
victor init                         # Interactive setup
victor init --force                 # Overwrite existing config
victor init --provider anthropic    # Pre-configure provider
victor init --model claude-sonnet-4-6-20250514
victor init --index                 # Build codebase index
```

**Options:**

| Option | Description |
|--------|-------------|
| `--force, -f` | Overwrite existing configuration |
| `--provider` | Pre-configure default provider |
| `--model` | Pre-configure default model |
| `--index/--no-index` | Build/skip codebase index |
| `--skip-git` | Skip git repository checks |
| `--quiet, -q` | Minimal output |

**Created Files:**

- `.victor/` - Configuration directory
- `.victor/init.md` - Project context file
- `.victor/config.yaml` - Local configuration

---

### victor serve

Start Victor as an HTTP API server.

```bash
victor serve                        # Default port 8765
victor serve --port 8080            # Custom port
victor serve --host 0.0.0.0         # Listen on all interfaces
victor serve --reload               # Auto-reload on changes
```

**Options:**

| Option | Description |
|--------|-------------|
| `--port` | Port number (default: 8765) |
| `--host` | Host address (default: 127.0.0.1) |
| `--reload` | Enable auto-reload for development |
| `--workers` | Number of worker processes |
| `--log-level` | Logging level |

**API Endpoints:**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | Send a message |
| `/capabilities` | GET | List available tools |
| `/capabilities/recommend` | GET | Recommend teams/workflows from shared catalogs |
| `/health` | GET | Health check |
| `/providers` | GET | List providers |

**Multi-key posture (single-trusted-operator enforcement):**

The server resolves ONE shared conversation and memory store; per-credential
ownership is not implemented yet (planned FOU-A4a / VAS-06). To keep a second
credential from exporting or resetting the first user's conversation or
memory, the default posture enforces a single authenticated principal: with
more than one entry in `VICTOR_API_KEYS`, the FIRST principal to use a
shared surface (chat conversation addressing, `/conversation/export`,
`/conversation/reset`, `/memory`) becomes its sticky owner for the server
session, and requests under a DIFFERENT `client_id` label are refused with
`409 MultiPrincipalRefused`.

If every configured key belongs to one trusted operator (key aliases), set
`VICTOR_SINGLE_OPERATOR_MODE=1` (or pass `single_operator_mode=True`) to
declare that explicitly and keep the shared multi-key posture.

---

### victor capabilities

Inspect shared capability catalogs and ask the framework recommendation engine for
the best team/workflow matches for a task.

```bash
victor capabilities
victor capabilities --vertical coding
victor capabilities recommend feature high
victor capabilities recommend feature high --mode build --vertical coding --json
```

**Examples:**

```bash
# Show all discovered capability catalogs
victor capabilities

# Restrict inspection to one vertical
victor capabilities --vertical coding

# Ask for framework-backed coordination suggestions
victor capabilities recommend feature high --mode build
```

---

### victor mcp

Run Victor as an MCP (Model Context Protocol) server.

```bash
victor mcp                          # Run in stdio mode
victor mcp --stdio                  # Explicit stdio mode
victor mcp --log-level DEBUG        # Verbose logging
```

**Options:**

| Option | Description |
|--------|-------------|
| `--stdio/--no-stdio` | Run in stdio mode (default: true) |
| `--log-level, -l` | Set logging level |

**Usage with MCP Clients:**

Add to Claude Desktop `config.json`:
```json
{
  "mcpServers": {
    "victor": {
      "command": "victor",
      "args": ["mcp"]
    }
  }
}
```

---

### `victor docs`

Open documentation.

```bash
victor docs [--local]
```

### `victor examples`

Show usage examples.

```bash
victor examples [TOPIC]
```

### `victor embedding`

Manage embedding models and caches (see also `victor index embedding`).

```bash
victor embedding [OPTIONS]
```

### `victor embeddings status`

Show embedding system status.

#### `victor embeddings clear`

Clear embedding cache.

### `victor security`

Security scanning and auditing.

```bash
victor security COMMAND [OPTIONS]
```

#### `victor security scan`

Run security scan on codebase.

#### `victor security audit`

Generate security audit report.

### `victor dashboard`

Launch the observability dashboard.

```bash
victor dashboard [OPTIONS]
```

| Option | Short | Description |
|--------|-------|-------------|
| `--port` | `-p` | Dashboard port (default: 8501) |
| `--host` | | Dashboard host |

## API Key Management

### victor keys

Manage API keys for cloud providers and services.

```bash
victor keys                         # List configured providers
victor keys --setup                 # Create template file
victor keys --set anthropic         # Set key (file storage)
victor keys --set anthropic --keyring  # Set key (secure keyring)
victor keys --migrate               # Migrate file to keyring
victor keys --services              # List external services
victor keys --set-service finnhub --keyring
```

**Options:**

| Option | Description |
|--------|-------------|
| `--setup, -s` | Create API keys template file |
| `--list, -l` | List configured providers |
| `--set <provider>` | Set API key for provider |
| `--set-service <svc>` | Set key for external service |
| `--keyring, -k` | Store in system keyring |
| `--migrate` | Migrate file keys to keyring |
| `--delete-keyring <prov>` | Remove provider from keyring |
| `--services` | List configured services |

**Supported Providers:**

- `anthropic` - Claude models
- `openai` - GPT models
- `google` - Gemini models
- `xai` - Grok models
- `deepseek` - DeepSeek models
- `mistral` - Mistral models
- `groqcloud` - Groq LPU
- `together` - Together AI
- `openrouter` - OpenRouter gateway
- `fireworks` - Fireworks AI
- And more...

**External Services:**

- `finnhub` - Stock data
- `fred` - Federal Reserve data
- `alphavantage` - Market data
- `newsapi` - News aggregation

---

## Provider Management

### victor provider list

List all available LLM providers.

```bash
victor provider list
```

Displays providers with status, features, and aliases.

---

### victor profiles

Manage saved provider/model profiles.

```bash
victor profiles                     # List profiles
victor profiles list                # Same as above
victor profiles show default        # Show profile details
victor profiles create fast --provider groqcloud --model llama3-70b
victor profiles delete old-profile
victor profiles set-default local
```

`victor profile ...` remains as a compatibility alias, but new scripts and
documentation should use `victor profiles ...`.

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `list` | List all profiles |
| `show <name>` | Show profile details |
| `create <name>` | Create new profile |
| `delete <name>` | Delete profile |
| `set-default <name>` | Set default profile |

**Profile Configuration:**

Profiles are stored in `~/.victor/profiles.yaml`:

```yaml
profiles:
  default:
    provider: anthropic
    model: claude-sonnet-4-5
  local:
    provider: ollama
    model: qwen2.5-coder:7b
  fast:
    provider: groqcloud
    model: llama-3.1-70b-versatile
```

---

### `victor test-provider`

Test provider connectivity and capabilities.

```bash
victor test-provider [OPTIONS]
```

| Option | Short | Description |
|--------|-------|-------------|
| `--provider` | `-p` | Provider to test |
| `--model` | `-m` | Model to test |
| `--verbose` | `-v` | Show detailed output |

## Model Management

### victor models

Manage Ollama models.

```bash
victor model list                   # List configured models
victor models remove old-model      # Remove model
victor models info qwen2.5-coder:7b # Show model details
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `list` | List downloaded models |
| `pull <model>` | Download a model |
| `remove <model>` | Delete a model |
| `info <model>` | Show model information |

---

## Tool Management

### victor tools

Manage and inspect available tools.

```bash
victor tools                        # List all tools
victor tools list                   # Same as above
victor tools list --enabled         # Only enabled tools
victor tools info read_file         # Tool details
victor tools enable tool-name       # Enable a tool
victor tools disable tool-name      # Disable a tool
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `list` | List available tools |
| `info <tool>` | Show tool details |
| `enable <tool>` | Enable a disabled tool |
| `disable <tool>` | Disable a tool |

---

## Configuration

### victor config

View and edit configuration.

```bash
victor config                       # Show all config
victor config show                  # Same as above
victor config get default_provider  # Get specific value
victor config set default_provider anthropic
victor config edit                  # Open in editor
victor config path                  # Show config file path
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `show` | Display current configuration |
| `get <key>` | Get a config value |
| `set <key> <value>` | Set a config value |
| `edit` | Open config in editor |
| `path` | Show config file path |
| `reset` | Reset to defaults |

**Configuration Options:**

| Key | Description |
|-----|-------------|
| `default_provider` | Default LLM provider |
| `default_model` | Default model |
| `tool_call_budget` | Max tool calls per turn |
| `airgapped_mode` | Enable air-gapped mode |
| `use_semantic_tool_selection` | Enable semantic tool selection |
| `unified_embedding_model` | Embedding model for RAG |

---

## Retrieval Operations

Victor's retrieval surface lives under the code graph and embedding index
(RAG-style ingest/search is provided by the victor-rag vertical, not a
top-level command):

```bash
victor graph query "authentication"   # Code-graph retrieval
victor graph similar <symbol>         # Similar-code lookup
victor index embedding --help         # Embedding index operations
```

## victor rag

Retrieval-Augmented Generation operations.

```bash
# Ingest documents
victor rag ingest ./docs --recursive --pattern "*.md"
victor rag ingest https://example.com/docs
victor rag ingest ./README.md --type markdown

# Search and query
victor rag search "authentication"
victor rag search "error handling" --top-k 10
victor rag query "How do I add a provider?" --synthesize

# Management
victor rag list                     # List documents
victor rag stats                    # Show statistics
victor rag delete doc_abc123        # Delete document

# Demos
victor rag demo docs                # Ingest project docs
victor rag demo-sec --preset faang  # SEC filings demo
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `ingest <source>` | Ingest file, directory, or URL |
| `search <query>` | Search knowledge base |
| `query <question>` | Query with optional synthesis |
| `list` | List all documents |
| `stats` | Show knowledge base stats |
| `delete <id>` | Delete a document |
| `demo` | Run documentation demo |
| `demo-sec` | SEC filings demo |

**Ingest Options:**

| Option | Description |
|--------|-------------|
| `--recursive, -r` | Recursively ingest directory |
| `--pattern, -p` | Glob pattern (e.g., "*.md") |
| `--type, -t` | Document type: auto, text, markdown, code, pdf, html |
| `--id` | Custom document ID |

**Query Options:**

| Option | Description |
|--------|-------------|
| `--synthesize, -S` | Use LLM to synthesize answer |
| `--provider, -p` | LLM provider for synthesis |
| `--model, -m` | Model for synthesis |
| `--top-k, -k` | Number of results |

---

## Benchmark Operations

### victor benchmark

Run AI coding benchmarks.

```bash
# List and setup
victor benchmark list               # List available benchmarks
victor benchmark setup swe-bench --max-tasks 10

# Run benchmarks
victor benchmark run swe-bench --max-tasks 10 --profile default
victor benchmark run humaneval --model claude-3-sonnet
victor benchmark run mbpp --output results.json

# Compare and leaderboard
victor benchmark compare --benchmark swe-bench
victor benchmark leaderboard --benchmark swe-bench
victor benchmark capabilities       # Framework comparison
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `list` | List available benchmarks |
| `setup <bench>` | Setup benchmark repos |
| `run <bench>` | Run a benchmark |
| `compare` | Compare with other frameworks |
| `leaderboard` | Show benchmark leaderboard |
| `capabilities` | Compare framework capabilities |

**Available Benchmarks:**

| Benchmark | Description |
|-----------|-------------|
| `swe-bench` | Real-world GitHub issue resolution |
| `swe-bench-lite` | Curated SWE-bench subset |
| `humaneval` | Code generation from docstrings |
| `mbpp` | Mostly Basic Python Problems |

**Run Options:**

| Option | Description |
|--------|-------------|
| `--max-tasks, -n` | Maximum tasks to run |
| `--model, -m` | Model to use |
| `--profile, -p` | Victor profile |
| `--output, -o` | Output file (JSON) |
| `--timeout, -t` | Timeout per task (seconds) |
| `--max-turns` | Max conversation turns |
| `--parallel` | Parallel tasks |
| `--resume, -r` | Resume from checkpoint |

---

## Workflow Management

### victor workflow

Manage YAML workflows.

```bash
victor workflow validate path/to/workflow.yaml
victor workflow render workflow.yaml --format ascii
victor workflow list                # List workflows
victor workflow run my_workflow     # Execute workflow
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `validate <path>` | Validate workflow YAML |
| `render <path>` | Render workflow graph |
| `list` | List available workflows |
| `run <name>` | Execute a workflow |

**Render Formats:**

- `ascii` - ASCII art diagram
- `mermaid` - Mermaid diagram
- `json` - JSON structure

---

### victor scheduler

Manage workflow scheduling.

```bash
# Service management
victor scheduler start              # Start in foreground
victor scheduler start --daemon     # Start as background daemon
victor scheduler stop               # Stop daemon
victor scheduler status             # Show status

# Schedule management
victor scheduler list               # List schedules
victor scheduler add daily_check --cron "0 9 * * *" --yaml workflow.yaml
victor scheduler remove schedule_id
victor scheduler history            # Show execution history

# Installation
victor scheduler install            # Generate systemd service
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `start` | Start scheduler service |
| `stop` | Stop scheduler daemon |
| `status` | Show scheduler status |
| `list` | List scheduled workflows |
| `add` | Schedule a workflow |
| `remove` | Remove a schedule |
| `history` | Show execution history |
| `install` | Generate systemd service file |

**Cron Expression Examples:**

| Expression | Description |
|------------|-------------|
| `0 9 * * *` | Daily at 9 AM |
| `0 */2 * * *` | Every 2 hours |
| `0 0 * * MON` | Every Monday at midnight |
| `@hourly` | Every hour |
| `@daily` | Every day at midnight |

---

## Session Management

### victor data session

Manage conversation sessions (canonical path; `victor session ...` also works
as a hidden legacy alias).

```bash
victor data session list                # List sessions
victor data session list --all          # List all sessions
victor data session show session_id     # Show session details
victor data session search "keyword"    # Search sessions
victor data session delete session_id   # Delete session
victor data session export              # Export all sessions to JSON (legacy array)
victor data session clear               # Clear all sessions
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `list` | List saved sessions |
| `show <id>` | Show session details |
| `search <query>` | Search sessions |
| `delete <id>` | Delete a session |
| `export` | Export sessions: all (legacy array), or one via `--session-id [--format]` |
| `import <path>` | Import a claude/codex/chatgpt/victor transcript as a session |
| `handoff <claude\|codex>` | Hand a session to another agent (export + install) |
| `clear` | Clear all sessions |

**Interop examples:**

```bash
victor data session import ~/.claude/projects/<slug>/<uuid>.jsonl --dry-run
victor data session import rollout.jsonl --format codex --json
victor data session export --session-id s_abc123 --format claude
```

**Options:**

| Option | Description |
|--------|-------------|
| `--limit, -n` | Maximum results |
| `--all` | Show all (no limit) |
| `--json` | Output as JSON |

---

## Vertical Management

### victor vertical

Manage vertical packages (plugins).

```bash
# Installation
victor vertical install victor-security
victor vertical install "victor-security>=1.0.0"
victor vertical install git+https://github.com/user/victor-security.git
victor vertical install ./local/path

# Management
victor vertical list                # List all verticals
victor vertical list --source installed
victor vertical search security     # Search verticals
victor vertical info security       # Show details
victor vertical uninstall victor-security

# Creation
victor vertical create security --description "Security analysis"
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `install <pkg>` | Install a vertical |
| `uninstall <name>` | Uninstall a vertical |
| `list` | List verticals |
| `search <query>` | Search verticals |
| `info <name>` | Show vertical info |
| `create <name>` | Create a new contract-first vertical scaffold |

**List Filters:**

| Option | Description |
|--------|-------------|
| `--source` | Filter: all, installed, builtin, available |
| `--category, -c` | Filter by category |
| `--tags, -t` | Filter by tags |
| `--verbose, -v` | Show detailed info |

---

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error |
| 2 | Invalid arguments |
| 130 | Interrupted (Ctrl+C) |

---

## Global Options

These options are available for most commands:

| Option | Description |
|--------|-------------|
| `--help` | Show help message |
| `--version` | Show version |
| `--log-level` | Set logging level (DEBUG, INFO, WARNING, ERROR) |
| `--debug` | Enable debug mode |
| `--quiet, -q` | Minimal output |

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `VICTOR_PROVIDER` | Default provider |
| `VICTOR_LOG_LEVEL` | Logging level |
| `VICTOR_CONFIG_DIR` | Config directory override |
| `VICTOR_AIRGAPPED` | Enable air-gapped mode |
| `VICTOR_SKIP_ENV_FILE` | Skip .env file loading |

**Provider API Keys:**

| Variable | Provider |
|----------|----------|
| `ANTHROPIC_API_KEY` | Anthropic (Claude) |
| `OPENAI_API_KEY` | OpenAI |
| `GOOGLE_API_KEY` | Google (Gemini) |
| `XAI_API_KEY` | xAI (Grok) |
| `DEEPSEEK_API_KEY` | DeepSeek |
| `GROQ_API_KEY` | Groq |
| `TOGETHER_API_KEY` | Together AI |
| `OPENROUTER_API_KEY` | OpenRouter |

---

## See Also

- [CLI Mode Guide](./cli-reference.md) - Interactive prompt-toolkit CLI interface
- [Tool Catalog](../reference/tools/catalog.md) - Available tools
- [Provider Reference](providers.md) - Provider details
- [Workflow DSL](../guides/workflow-development/dsl.md) - Workflow syntax
