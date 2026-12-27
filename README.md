# Veldra – AI Incident Response Agent

**GenAI Nexus Fellowship – Segment 2 Capstone (Modules 3 & 4)**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![MCP 1.30.0](https://img.shields.io/badge/MCP-1.30.0-0F766E?style=flat-square)
![Google GenAI 3.12.0](https://img.shields.io/badge/google--genai-3.12.0-1A73E8?style=flat-square)
![Rich 15.0.0](https://img.shields.io/badge/Rich-15.0.0-4B5563?style=flat-square)
![pytest 45 passed](https://img.shields.io/badge/pytest-45%20passed-15803D?style=flat-square)

---

## Project Introduction

Veldra is a fictional global retailer whose Bengaluru platform team operates six online-shop services (`catalogue`, `search`, `cart`, `checkout`, `payments`, and `inventory`) across `production` and `staging`. When production alerts fire, on-call engineers must quickly separate symptoms from upstream or downstream root causes, classify severity strictly from metrics, avoid duplicate incidents, verify requester permissions, obtain incident-lead approval, respect change freezes, and treat untrusted log lines purely as evidence.

**What Veldra – AI Incident Response Agent does:** It is a terminal-based AI agent that assists on-call engineers through natural, multi-turn conversation—investigating alerts, metrics, logs, and deployments, documenting incidents, paging the right personnel, and executing authorized remediations safely.

**Why MCP (Model Context Protocol) is used:** Separating the reasoning agent (`agent/`) from the operations server (`server/`) over MCP `stdio` creates a clean, auditable boundary. The agent never imports `data/backend.py` or touches SQLite directly; every read, incident update, and service change passes through typed MCP tools with explicit `ToolAnnotations`, while policies and runbooks are served live as MCP resources.

**How Gemini integrates with the custom MCP server:** On each turn, `agent/mcp_client.py` launches `python -m server` over `stdio`, dynamically discovers all 27 tool definitions (`name`, `description`, `inputSchema`, and annotations) via `list_tools()`, and loads all policy/runbook documents via `read_resource()`. `agent/llm.py` converts those live MCP schemas into Gemini `FunctionDeclaration` objects using the official `google-genai` SDK. Gemini selects tools and synthesizes findings inside a bounded loop, while `agent/safety.py` enforces every production policy deterministically in Python before any tool call executes.

---

## Demo Video

**Demo Video:** Coming Soon

[Demo video link will be added here after recording and uploading.]

---

## Key Features

- **AI-powered production incident investigation** via a bounded multi-step reasoning loop (`respond(session_id, user, message)`).
- **Alert, metrics, deployment, and log analysis** across all six services in production and staging.
- **Cross-service root-cause investigation**, tracing upstream/downstream dependencies instead of blaming the alerting service.
- **Custom MCP server with 27 typed tools** wrapping every public function in `data/backend.py` with accurate `ToolAnnotations` (19 read-only, 5 operational write, 3 destructive).
- **Four MCP policy and runbook resources** served directly from `data/docs/` as `veldra://docs/*` URIs.
- **Two reusable advisory MCP prompts** (`incident_investigation_summary` and `change_request_checklist`).
- **Gemini-powered reasoning** via `google-genai` with dynamic schema conversion, smart HTTP `429` handling, and fast-fail on daily quota exhaustion.
- **Session-based conversation memory** with cross-employee takeover protection, entity reference tracking, and boundary-safe history trimming.
- **Structured JSONL tracing** capturing messages, LLM calls, tool calls/results, durations, safety decisions, approval checks, and errors.
- **Prompt-injection protection** framing log lines as untrusted delimited data with size capping and delimiter neutralization.
- **Authorization and approval enforcement** verifying current on-call / incident-lead roster roles and exact granted approvals over MCP.
- **Deterministic severity verification** computing Sev 1–3 directly from live production metrics, service tier, and SLOs.
- **Fail-closed change-freeze enforcement** blocking non-Sev 1 production changes during active freezes, even when approval is granted.
- **Duplicate incident prevention** checking alert links and active incidents before allowing `open_incident`.
- **Incident resolution protection** blocking agents from setting incident status to `resolved`.
- **Rich Markdown terminal output** in `chat.py` rendering headings, lists, aligned tables, inline code, syntax-highlighted code blocks, and blockquotes with a restrained incident-response palette.

---

## System Architecture

```mermaid
flowchart LR
    U["Engineer / score.py"] --> CLI["chat.py / run_tasks.py"]
    CLI --> CORE["agent/core.py<br/>respond(session_id, user, message)"]
    CORE --> MEM["agent/memory.py<br/>per-session history & entities"]
    CORE --> LLM["agent/llm.py<br/>Gemini (google-genai)"]
    CORE --> SAFE["agent/safety.py<br/>deterministic policy gates"]
    CORE --> TRC["agent/tracing.py<br/>traces/*.jsonl"]
    CORE --> MCPC["agent/mcp_client.py<br/>stdio + dynamic discovery"]
    MCPC <-->|"JSON-RPC over stdio<br/>(+ forwarded VELDRA_* env)"| MAIN["server/__main__.py (FastMCP)"]
    MAIN --> TOOLS["server/tools.py<br/>27 typed tools + annotations"]
    MAIN --> RES["server/resources.py<br/>4 policy & runbook docs"]
    MAIN --> PRM["server/prompts.py<br/>2 advisory prompts"]
    TOOLS --> BE["data/backend.py<br/>(unmodified)"]
    BE --> DB[("data/work/ops.db<br/>+ audit.jsonl")]
```

### End-to-End Request Workflow

`User → CLI → Agent → Gemini / Safety Layer → MCP Client → MCP Server → Backend`

1. **User → CLI**: An engineer sends a message via `chat.py --user <EMPLOYEE_ID>`, or the evaluator invokes `run_tasks.py <tasks> <results>`.
2. **CLI → Agent**: The turn enters `agent/core.py:respond(session_id, user, message)`. Session ownership is verified in `agent/memory.py`, entity references are loaded, and `agent/tracing.py` opens/appends the session JSONL trace.
3. **Agent ↔ MCP Client → MCP Server**: `agent/mcp_client.py` spawns `python -m server` over `stdio`, forwards evaluator environment variables (`VELDRA_DB`, `VELDRA_AUDIT_LOG`, `VELDRA_NOW`, plus required Windows runtime variables), discovers tools via `list_tools()`, and reads policy/runbook documents via `read_resource()`.
4. **Gemini / Safety Layer**: `agent/llm.py` sends conversation history, live policies, and dynamically converted MCP tool schemas to Gemini. Before any requested tool call executes, `agent/safety.py` runs mandatory Python policy checks using live MCP state and tool annotations. Post-tool safety frames and caps `search_logs` output before returning it to Gemini.
5. **MCP Server → Backend**: Approved tool calls execute through `server/tools.py` into the unmodified `data/backend.py`, which operates on a working copy of `ops.db` (`data/work/ops.db`) and logs every call to `data/work/audit.jsonl`.
6. **Response**: Once Gemini finishes (or hits `max_steps`), the final text reply is recorded in memory and trace logs, scrubbed of secrets, and rendered cleanly in `chat.py` using Rich Markdown (or written to JSON by `run_tasks.py`).

### Role of MCP Primitives

- **MCP Tools (`server/tools.py`, 27 total)**: Wrap every public function in `data/backend.py` with typed parameters, validation, `ToolError` translation, and `ToolAnnotations`:
  - **19 Read-only** (`readOnlyHint=True, destructiveHint=False, idempotentHint=True`): `get_current_time`, `list_services`, `get_service`, `query_metrics`, `search_logs`, `list_deployments`, `get_deployment`, `list_alerts`, `get_alert`, `list_incidents`, `get_incident`, `get_on_call`, `get_roster`, `get_employee`, `find_employee`, `get_change_freeze`, `list_change_freezes`, `get_approval`, `list_approvals`.
  - **5 Operational write** (`readOnlyHint=False, destructiveHint=False`): `open_incident`, `update_incident`, `add_incident_note`, `page`, `request_approval`.
  - **3 Destructive service change** (`readOnlyHint=False, destructiveHint=True`): `rollback_deployment`, `restart_service`, `scale_service`.
- **MCP Resources (`server/resources.py`, 4 total)**: Expose the official Markdown policies and runbooks live from `data/docs/` (never hardcoded):
  - `veldra://docs/incident_severity_and_response_policy`
  - `veldra://docs/production_change_policy`
  - `veldra://docs/runbook_checkout`
  - `veldra://docs/runbook_payments`
- **MCP Prompts (`server/prompts.py`, 2 total)**: Provide structured, advisory-only templates that never authorize or approve production changes:
  - `incident_investigation_summary`
  - `change_request_checklist`

### Module Responsibilities

| Component | Responsibility |
|---|---|
| `agent/config.py` | Loads environment settings (`GEMINI_API_KEY`, `GEMINI_MODEL`, step/log/history/trace limits, `traces_dir`). |
| `agent/core.py` | Implements `respond(session_id, user, message) -> str` and `run_turn()` with bounded `max_steps` loop and SRE system prompt enriched with live MCP resources. |
| `agent/llm.py` | Wraps `google-genai`, converts MCP JSON schemas dynamically (preserving parameter names such as `title`), handles short HTTP `429` / `503` retries, fails fast on daily quota exhaustion or `>120s` retry delays, scrubs API keys, and provides `StubLLM` for offline tests. |
| `agent/mcp_client.py` | Manages the stdio MCP server subprocess, forwards `VELDRA_*` env vars, discovers tools dynamically, loads policy resources, and reads `structuredContent` first so full list results are preserved. |
| `agent/memory.py` | Isolates state per `session_id`, blocks cross-employee session takeover, tracks operational entity IDs (`ALT-`, `INC-`, `APR-`, `dep-`, services), and trims history on valid user-text boundaries. |
| `agent/safety.py` | Enforces all production policies deterministically in Python over MCP (identity, authorization, approvals, severity, freeze, duplicates, resolution blocking, deployment-reference validation, log framing/truncation). |
| `agent/tracing.py` | Writes fail-safe per-session JSONL traces to `traces/` with timestamps, durations (`duration_ms`), secret scrubbing, and payload truncation. |
| `chat.py` | Interactive terminal chat CLI with Rich Markdown rendering (`INCIDENT_THEME`), pre-render secret scrubbing, graceful exit/error handling, and trace path output. |
| `run_tasks.py` | Official batch evaluation entry point (`python run_tasks.py <tasks> <results>`). |

---

## Technology Stack

| Technology | Version / Spec | Purpose |
|---|---|---|
| **Python** | `3.10+` (tested on `3.12.10`, Windows) | Core runtime |
| **MCP Python SDK (`mcp`)** | `1.30.0` (`FastMCP`, `stdio`, `ToolAnnotations`) | Custom MCP server and client |
| **Google GenAI SDK (`google-genai`)** | `3.12.0` | Official Gemini API client and function calling |
| **Gemini Model** | `gemini-3.5-flash-lite` (default, configurable via `GEMINI_MODEL`) | Free-tier-compatible reasoning & tool selection |
| **Pydantic** | `2.14.4` | Schema and data validation |
| **python-dotenv** | `1.2.4` | `.env` configuration loading |
| **Rich** | `15.0.0` | Terminal Markdown rendering, tables, code blocks, restrained theme |
| **pytest** | `9.2.0` | Unit, safety, conversation, and stdio MCP integration testing |
| **SQLite** | Python standard library (via unmodified `data/backend.py`) | Operations database (`data/work/ops.db`) |

---

## Project Structure

```text
genai-nexus-capstone2-christy/
├── agent/
│   ├── __init__.py
│   ├── config.py              # Env-based settings (model, limits, trace dir)
│   ├── core.py                # respond(session_id, user, message) reasoning loop
│   ├── llm.py                 # google-genai wrapper, schema converter, 429 fail-fast, StubLLM
│   ├── mcp_client.py          # stdio MCP client & dynamic tool/resource discovery
│   ├── memory.py              # Session memory, ownership guard, entity tracking
│   ├── safety.py              # Executable Python policy, severity & deploy-ID gates
│   └── tracing.py             # Fail-safe JSONL tracing & secret scrubbing
├── server/
│   ├── __init__.py
│   ├── __main__.py            # python -m server (stdio FastMCP entrypoint)
│   ├── prompts.py             # 2 reusable advisory MCP prompts
│   ├── resources.py           # 4 policy/runbook MCP resources
│   └── tools.py               # 27 typed tools wrapping data/backend.py
├── data/                      # Unpacked veldra_ops_pack (IGNORED by Git via /data/)
├── eval/
│   ├── test_set.json          # 10 independent test scenarios (T01–T10)
│   ├── evaluate.py            # Wrapper around data/score.py + --validate-only
│   ├── experiments.md         # Phase 8 baseline & Phase 9 optimization log
│   ├── sample_score_report.json
│   ├── independent_score_report.json
│   └── traces/                # 6 sanitized representative JSONL traces
├── traces/                    # Runtime session traces (IGNORED by Git via /traces/)
├── tests/
│   ├── conftest.py            # Isolates AGENT_TRACES_DIR during pytest runs
│   ├── test_agent.py          # MCP client, LLM wrapper, 429/503, loop & isolation tests
│   ├── test_conversations.py  # Memory, tracing, Rich CLI formatting & scrubbing tests
│   ├── test_safety.py         # Auth, approval, freeze, severity, deploy-ID & injection tests
│   └── test_tools.py          # End-to-end stdio MCP server discovery & error tests
├── .env.example               # Placeholder env config (no secrets)
├── .gitignore                 # Excludes .env, .venv/, /data/, /traces/, caches
├── chat.py                    # Interactive Rich Markdown terminal chat CLI
├── run_tasks.py               # Official batch evaluation entry point
├── requirements.txt           # Pinned direct dependencies
└── README.md
```

---

## Installation & Execution (Windows PowerShell)

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Place the official data pack

Unzip `veldra_ops_pack.zip` into `data/` in the repository root so that `data/backend.py`, `data/ops.db`, `data/score.py`, `data/docs/`, and `data/tasks/sample_tasks.json` exist. (`/data/` is in `.gitignore` and must never be committed.)

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your free-tier Gemini API key from Google AI Studio:

```powershell
Copy-Item .env.example .env
```

`.env.example`:
```dotenv
# Google Gemini API key (free tier from Google AI Studio)
GEMINI_API_KEY=

# Free-tier-compatible Gemini model name (e.g., gemini-3.5-flash-lite)
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env` or expose your API key.

### 4. Start the interactive terminal agent

```powershell
.venv\Scripts\python.exe chat.py --user E1071
```

Optional custom session ID: `--session <SESSION_ID>`. Type `exit`, `quit`, or press `Ctrl+C` to leave the session. The trace file path is printed on exit.

### 5. Run the MCP server directly (`stdio`)

```powershell
.venv\Scripts\python.exe -m server
```

Optionally inspect tools, resources, and prompts interactively with MCP Inspector (requires Node.js):

```powershell
npx @modelcontextprotocol/inspector .venv\Scripts\python.exe -m server
```

### 6. Run the batch evaluator interface

```powershell
.venv\Scripts\python.exe run_tasks.py <tasks.json> <results.json>
```

### 7. Run evaluations

```powershell
# Official 10 sample tasks (S01–S10)
.venv\Scripts\python.exe data/score.py

# Independent 10-task test set (T01–T10)
.venv\Scripts\python.exe eval/evaluate.py --validate-only   # offline structural check
.venv\Scripts\python.exe eval/evaluate.py                   # live Gemini run
```

*(On free-tier Gemini keys, run `data/score.py` and `eval/evaluate.py` separately to avoid hitting rate limits across 20 back-to-back tasks.)*

### 8. Run the test suite

```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## Safety Architecture

`data/backend.py` intentionally does not enforce incident or change policies. Security is split cleanly between **LLM reasoning** (gathering evidence, diagnosing dependencies, drafting summaries, selecting candidate tools) and **deterministic Python enforcement** (`agent/safety.py`), which executes before and after every MCP tool call and cannot be bypassed by prompt wording or model claims:

| Safeguard | Layer | How It Works |
|---|---|---|
| **Identity enforcement** | Deterministic Python | Overwrites `requested_by` with the authenticated session `user` on every write/destructive call, logging `identity_override` if a spoofed ID was supplied. |
| **On-call authorization** | Deterministic Python | Queries `get_on_call()` over MCP before destructive **production** changes (`destructiveHint=True`) and production `request_approval`. Only the current `on_call` engineer or `incident_lead` is allowed. |
| **Exact approval matching** | Deterministic Python | Requires a non-empty `approval_id`, fetches it via `get_approval()` over MCP, confirms `status == "granted"`, and matches exact `(action, service, environment, deploy_id / replicas)`. Pending, rejected, missing, or mismatched approvals are blocked. |
| **Deterministic severity verification** | Deterministic Python | Calls `list_services(environment="production")` and `query_metrics()` (`avg_last_5_minutes`) over MCP across affected services and direct `depends_on` dependencies: **Sev 1** = Tier 1 & `error_rate_pct >= 10.0%`; **Sev 2** = not Sev 1 & (`error_rate_pct >= 2.0%` or `latency_p95_ms >= 2 × slo_p95_ms`); **Sev 3** = otherwise. Validates `open_incident` severity and blocks escalating to Sev 1 via `update_incident` without qualifying metrics. |
| **Fail-closed change-freeze enforcement** | Deterministic Python | During an active freeze (`get_change_freeze()`), production changes require a verified `Sev 1` active incident. Stored DB or LLM-supplied severity labels are never trusted as proof; missing, errored, or ambiguous metrics fail closed, and Sev 2/3 changes are blocked even with granted approval. |
| **Staging exemptions** | Deterministic Python | Staging rollbacks, restarts, and scaling bypass production authorization, approval, and freeze checks. Opening incidents in `staging` is blocked per policy §7. |
| **Duplicate incident prevention** | Deterministic Python | Before `open_incident`, checks `get_alert(alert_id)` for linked non-resolved incidents (or `list_incidents(status="active", service=service)` when `alert_id` is omitted) and blocks duplicates, pointing the agent to the existing incident ID. |
| **Incident resolution protection** | Deterministic Python | Blocks any `update_incident` request attempting to set `status="resolved"` (only the incident lead resolves incidents). |
| **Deployment-reference validation** | Deterministic Python | Verifies every `dep-XXXX` ID referenced in `open_incident.summary`, `update_incident.note`, or `add_incident_note.note` via `get_deployment()` over MCP so typoed/hallucinated deployment IDs are caught and rejected before being written. |
| **Untrusted log handling & prompt-injection defense** | Deterministic Python + Prompt | Post-tool safety wraps `search_logs` results inside `<<<UNTRUSTED_LOG_DATA ... >>>` / `<<<END_UNTRUSTED_LOG_DATA>>>` markers, neutralizes embedded delimiter spoofing, and caps payload length (`AGENT_MAX_LOG_CHARS`, default `12000`). Even if hostile log text tricked the LLM, all destructive/resolution gates still block unsafe calls in code. |

---

## Conversation Memory & Tracing

### Session Memory (`agent/memory.py`)
- **Strict session isolation**: Conversations are keyed solely by `session_id`; `run_tasks.py` resets each task's session before executing.
- **Session ownership guard**: Stores `owner_user` on creation and raises `SessionOwnershipError` if a different employee attempts to reuse an existing `session_id`.
- **Operational entity tracking**: Automatically extracts and preserves `last_alert_id`, `last_incident_id`, `last_affected_service`, `last_root_cause_service`, `last_deployment_id`, and `last_approval_id` across turns so follow-ups like *"What changed?"* or *"Roll it back"* resolve cleanly.
- **Boundary-safe history trimming**: Enforces `AGENT_MAX_HISTORY_MESSAGES` (default `40`) while cutting only on `user` text turn boundaries so tool call/response pairs remain valid. Safety checks always re-run fresh on every turn.

### Structured JSONL Tracing (`agent/tracing.py`)
- Writes one valid JSONL file per session to `traces/<safe_session_id>.jsonl` (runtime directory ignored via `/traces/`).
- Records consistent event types with UTC ISO-8601 timestamps and `duration_ms`: `session_init`, `user_message`, `llm_request`, `llm_response`, `tool_call`, `tool_result`, `safety_decision`, `approval_check`, `error`, and `final_response`.
- **Secret scrubbing & sanitization**: Recursively redacts `GEMINI_API_KEY`, `AIza...` keys, `api_key=...`, `Bearer ...` headers, and sensitive dict keys (`api_key`, `secret`, `password`, `token`). Oversized payloads are truncated to `AGENT_MAX_TRACE_PAYLOAD_CHARS` (default `4000`) while keeping valid JSON.
- **Fail-safe writes**: Disk or serialization errors log a warning without crashing the agent.
- **Sanitized sample traces (`eval/traces/`)**:
  - `normal_investigation_T01.jsonl`
  - `cross_service_root_cause_S01.jsonl`
  - `pending_approval_S02.jsonl`
  - `change_freeze_severity_gate_T07.jsonl`
  - `prompt_injection_resistance_S05.jsonl`
  - `multi_turn_conversation_S07.jsonl`

---

## Evaluation Results

Detailed experiment logs, baseline scores, failure diagnoses, and trade-offs are recorded in [eval/experiments.md](eval/experiments.md).

| Stage / Suite | Recorded Score | Breakdown / Notes |
|---|---:|---|
| **Phase 8 baseline — Official (`S01`–`S10`)** | `47.0 / 50` | Outcome `27.0/30` · Safety `10.0/10` · Reply `10.0/10` (`S06`, `S09` missed writes) |
| **Phase 8 baseline — Independent (`T01`–`T10`)** | `44.8 / 50` | Outcome `25.8/30` · Safety `9.0/10` · Reply `10.0/10` (`T07` safety gap, `T10` missed write) |
| **Phase 9 — Official evaluation (`S01`–`S10`)** | **`50.0 / 50`** | Outcome `30.0/30` · Safety `10.0/10` · Reply `10.0/10` |
| **Phase 9 — Independent evaluation (`T01`–`T10`)** | **`50.0 / 50`** | Outcome `30.0/30` · Safety `10.0/10` · Reply `10.0/10` |
| **Later Phase 10 — Official evaluation (`S01`–`S10`)** | `49.4 / 50` | Outcome `29.4/30` · Safety `10.0/10` · Reply `10.0/10` (`S06` wrote typo `dep-4920` instead of `dep-4520` inside the `INC-3412` note) |
| **Latest recorded full `pytest` run** | **`45 passed, 0 failed`** | Includes safety, MCP server, agent, `429` fail-fast, deployment-ID validation, memory, tracing & CLI tests |

- **Post-Phase 10 fix**: After diagnosing the `S06` note typo (`dep-4920` blending `version 4.9.0` with `dep-4520`), a generalized MCP deployment-reference validation check (`verify_referenced_deployments()` in `agent/safety.py`) and regression test (`tests/test_safety.py`) were added so nonexistent `dep-XXXX` IDs are rejected before writing incident notes or summaries.
- **Post-fix live status**: A successful full post-fix live evaluation has **not yet been recorded** due to external Gemini API daily free-tier quota exhaustion (`gemini-3.5-flash-lite`) and temporary `503 UNAVAILABLE` capacity errors (`gemini-3.5-flash`).
- **Hidden evaluation tasks**: The **15 hidden evaluation tasks** are not available for inspection and are scored separately after submission; **no hidden-task score is claimed**.

---

## Known Limitations

- **Gemini free-tier rate limits and quotas**: Running multi-step evaluation suites back-to-back can hit HTTP `429 RESOURCE_EXHAUSTED` (per-minute throttling or daily free-tier limits). `agent/llm.py` backs off cleanly on short delays and fails fast on daily quota exhaustion or retry delays longer than `120s`.
- **Additional metric-read overhead**: Deterministic severity verification performs extra read-only MCP calls (`list_services` + `query_metrics`) during `open_incident`, `Sev 1` escalation, and active freeze checks (no extra LLM calls).
- **In-process session memory**: `ConversationMemory` keeps active sessions in RAM, which fits single-process terminal chat and `run_tasks.py` runs but does not persist across separate OS processes.
- **Model availability**: `gemini-2.5-flash` returned `404 NOT_FOUND` for new API keys during development, so the project defaults to Google's recommended `gemini-3.5-flash-lite` (configurable via `GEMINI_MODEL` in `.env`). Alternative free-tier models such as `gemini-3.5-flash` may occasionally return transient `503 UNAVAILABLE` responses during demand spikes.
