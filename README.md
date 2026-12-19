# Local News AI / Meridian — Evolving to Ruru (Personal Cognitive Digital Twin for Srivan)

A local-first Agentic AI web application powered by a locally running **Qwen 3.5 4B (`qwen3.5:4b`)** primary model (with optional explicit fallback `qwen2.5:7b`) via **Ollama**, a **Python + FastAPI** backend, **SQLite (`aiosqlite` + SQLAlchemy 2.x)** local persistence, free multi-source open research + optional **Brave Search API**, HTTP (`httpx` + `trafilatura` + `BeautifulSoup`) + read-only **Playwright Chromium** fallback extraction, **Personal Cognitive Intelligence (PCI)**, and a **React + TypeScript + Vite** dark-themed interface.

> **Current Phase (Part 07 Complete):** **Continuous Learning, Memory Evolution & Qwen3.5:4B Integration** (`learning_manager.py`, `profile_manager.py`, `pcm_consolidator.py`), SQLite schema `v9` (`continuous_learning_evolution`), prioritised post-turn triage, cross-turn paraphrase deduplication, reversible temporal aging, honest `seeded_hypothesis` provisional classification, persistent learning pause/resume/retry controls, and cumulative telemetry on top of Parts 01–06.

---

## Project Structure

```text
.
├── .env.example                 # Environment configuration reference
├── README.md                    # Setup and run instructions
├── data/                        # Reserved for local SQLite database in later parts
├── backend/
│   ├── requirements.txt         # Python dependencies
│   └── app/
│       ├── main.py              # FastAPI entry point & CORS configuration
│       ├── config.py            # Environment settings (Pydantic Settings)
│       ├── dependencies.py      # FastAPI dependency providers
│       ├── routers/
│       │   ├── health.py        # GET /api/health
│       │   ├── ollama.py        # GET /api/ollama/status, GET /api/ollama/models
│       │   └── chat.py          # POST /api/chat (SSE streaming & non-streaming)
│       ├── schemas/
│       │   ├── chat.py          # Chat request/response validation
│       │   └── ollama.py        # Ollama status/model schemas
│       └── services/
│           └── ollama_service.py # Dedicated Ollama API integration module
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.ts
    └── src/
        ├── App.tsx              # Application state, session chat & streaming orchestration
        ├── index.css            # Dark-theme desktop UI styles
        ├── services/
        │   └── api.ts           # Backend API & SSE stream client
        ├── types/
        │   └── chat.ts          # TypeScript domain types
        └── components/
            ├── Sidebar.tsx      # Navigation, session chats & Ollama status card
            ├── HeaderBar.tsx    # Active session title & status pills
            ├── EmptyState.tsx   # Welcome view & prompt starters
            ├── ChatMessages.tsx # Message list, streaming cursor & error states
            ├── MessageContent.tsx # Markdown & fenced code block renderer
            └── ChatInput.tsx    # Auto-resizing composer, Send & Stop controls
```

---

## Prerequisites (Windows)

- **Python 3.11+**
- **Node.js 20+** and **npm**
- **Ollama** installed locally with `qwen3.5:4b` available (and optional `qwen2.5:7b` explicit fallback)

Verify your local Ollama service and model in PowerShell:

```powershell
ollama --version
ollama list
```

If `qwen3.5:4b` is not listed yet, pull it manually:

```powershell
ollama pull qwen3.5:4b
```

If the Ollama daemon is not already running in the background, start it in a dedicated PowerShell terminal:

```powershell
ollama serve
```

---

## Configuration

Copy `.env.example` to `.env` if you want to customize defaults:

```powershell
Copy-Item .env.example .env
```

Default backend settings:

- `OLLAMA_BASE_URL=http://localhost:11434`
- `OLLAMA_MODEL=qwen3.5:4b`
- `OLLAMA_FALLBACK_MODEL=qwen2.5:7b` (explicit selection only — never auto-switched silently)
- `OLLAMA_ENABLE_THINKING=false`
- `CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`

### Internet Search Configuration (100% Free Default — No API Key Required)

By default, `SEARCH_PROVIDER=free` uses open-source **DuckDuckGo (`ddgs`) + public Google News RSS fallback** — **no API keys, signups, or paid plans required**.

If you ever optionally want to use Brave Search instead, set `SEARCH_PROVIDER=brave` and `BRAVE_SEARCH_API_KEY=...` in `.env`.

```env
SEARCH_PROVIDER=free
BRAVE_COUNTRY=IN
BRAVE_SEARCH_LANG=en
BRAVE_UI_LANG=en-IN
BRAVE_SEARCH_TIMEOUT=20
```

> Backend environment variables are never exposed to the frontend bundle. Only `VITE_*` variables are read by Vite.

---

## Setup & Startup (Windows PowerShell)

### 1. Backend (FastAPI)

Open a PowerShell terminal in the project root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend API will run at `http://127.0.0.1:8000`.

### 2. Frontend (React + Vite)

Open a second PowerShell terminal in the project root:

```powershell
cd frontend
npm install
npm run dev
```

Frontend UI will run at `http://localhost:5173` (or `http://127.0.0.1:5173`).

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend liveness and browser capability/runtime check |
| `GET` | `/api/diagnostics` | Non-secret diagnostics across Backend, Ollama, SQLite, Brave, and Browser |
| `GET` | `/api/ollama/status` | Checks if Ollama is reachable and if configured model is installed |
| `GET` | `/api/ollama/models` | Lists local Ollama models and verifies configured model |
| `GET` | `/api/search/status` | Reports Brave Search configuration & availability (never returns API key) |
| `GET` | `/api/settings` | Returns current persistent non-secret application settings |
| `PATCH` | `/api/settings` | Updates research mode, regional defaults, freshness, result count, and browser fallback |
| `POST` | `/api/settings/reset` | Restores application settings to server defaults |
| `GET` | `/api/conversations` | Lists saved conversations ordered by most recent activity |
| `POST` | `/api/conversations` | Creates a new persistent conversation |
| `GET` | `/api/conversations/{conversation_id}` | Retrieves conversation messages, tool activities, and persisted sources |
| `PATCH` | `/api/conversations/{conversation_id}` | Updates conversation title or archive status |
| `DELETE` | `/api/conversations/{conversation_id}` | Deletes a conversation and cascade-deletes messages and sources |
| `POST` | `/api/chat` | Direct baseline chat endpoint (`stream: true` SSE or `stream: false` JSON) |
| `GET` | `/api/agent/tools` | Lists registered tool schemas exposed to Qwen |
| `POST` | `/api/agent/chat` | Agentic chat endpoint with native tool calling, PCI context injection, research tools, citations, and SSE streaming |
| `GET` | `/api/profile` | Current PCI user profile summary, preferences, and personal knowledge |
| `GET` | `/api/profile/domains` | Isolated domain-specific profiles (experience, expertise, preferences, patterns, biases) |
| `POST` | `/api/profile/knowledge` | Manually add user-reported identity, experience, expertise, or preference entries |
| `PATCH` / `DELETE` | `/api/profile/knowledge/{knowledge_id}` | Edit or delete personal knowledge records |
| `GET` / `POST` | `/api/profile/observations` | List or manually report behavioral/reasoning/bias observations |
| `PATCH` / `DELETE` | `/api/profile/observations/{observation_id}` | Confirm, reject, correct, or delete an observation |
| `POST` | `/api/profile/feedback` | Submit answer helpfulness, depth (`too_detailed`/`too_brief`), or preference updates |
| `GET` | `/api/profile/history` | Versioned profile change snapshots (`profile_versions`) |
| `GET` / `POST` | `/api/profile/learning/status` / `process` | Inspect or trigger the persistent post-turn learning queue (`profile_update_jobs`) |

### `POST /api/agent/chat` Request Format

```json
{
  "session_id": "session-123",
  "message": "Calculate 125 multiplied by 48.",
  "messages": [],
  "model": "qwen2.5:7b",
  "temperature": 0.2
}
```

### `POST /api/agent/chat` SSE Event Formats

- `start`: `{"type": "start", "session_id": "...", "model": "qwen2.5:7b"}`
- `status`: `{"type": "status", "stage": "understanding|calling_tool|searching_news|searching_web|reading_webpage|receiving_result|research_complete|preparing_response", "message": "..."}`
- `tool_call`: `{"type": "tool_call", "call_id": "...", "tool_name": "search_news", "arguments": {...}, "iteration": 1}`
- `tool_result`: `{"type": "tool_result", "call_id": "...", "tool_name": "search_news", "success": true, "output": {...}, "error": null, "truncated": false, "duration_ms": 2}`
- `token`: `{"type": "token", "content": "..."}`
- `sources`: `{"type": "sources", "citations": [...], "failed_sources": [...], "verification_status": "verified|qualified|conflicting|insufficient_evidence", "counts": {"total": 2, "fetched": 2, "discovered_only": 0, "failed": 0, "independent_fetched": 2, "syndicated": 0}}`
- `done`: `{"type": "done", "session_id": "...", "model": "qwen2.5:7b", "iterations": 2, "tool_calls_count": 1, "sources_count": 1}`
- `error`: `{"type": "error", "error": "...", "error_code": "...", "recoverable": true}`

---

## Automated Test Suite (Windows PowerShell)

From the repository root:

```powershell
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run live Ollama (`qwen2.5:7b`) & real process restart end-to-end tests:

```powershell
cd backend
$env:RUN_LIVE_TESTS = "1"
.\.venv\Scripts\python.exe -m unittest tests.test_live_qwen_e2e -v
Remove-Item Env:RUN_LIVE_TESTS
```

Run frontend TypeScript validation and production build:

```powershell
cd frontend
npm run build
```

---

## Manual Smoke-Test Guide (Windows PowerShell)

### 1. Start Ollama & Verify Model
```powershell
ollama list
# Pull model if missing:
# ollama pull qwen2.5:7b
ollama serve
```
*(Skip `ollama serve` if the Windows Ollama tray/service is already listening on `http://localhost:11434`.)*

### 2. Start FastAPI Backend
In a second PowerShell window from the project root:
```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```
API docs & URLs: `http://127.0.0.1:8000/docs`, Health: `http://127.0.0.1:8000/api/health`, Diagnostics: `http://127.0.0.1:8000/api/diagnostics`

### 3. Start React Frontend
In a third PowerShell window from the project root:
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.

### 4. Check Application Health & Diagnostics
```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/api/diagnostics | ConvertTo-Json -Depth 4
```
Confirm in UI header: **Local LLM Ready**, model `qwen3.5:4b` (with explicit non-silent fallback option `qwen2.5:7b`), and **Auto Research** pill.

### 5. Send a Local-Only / Stable Question
- Open **Settings** (gear icon) -> select **Local Only** -> click **Save Settings**.
- Send: `Calculate 125 multiplied by 48.` and verify `calculate` executes (`6000`) with zero internet calls.
- Send: `What happened in India today?` and verify the assistant honestly reports that live internet verification is unavailable in Local Only mode.

### 6. Send a Current-Affairs Question & Observe Research (Requires `BRAVE_SEARCH_API_KEY` in `.env`)
- Switch back to **Automatic Research** in **Settings** and save.
- Send: `What happened in India today?`

### 7. Observe Web Search & Webpage Reading
Watch live status steps in the assistant message card: `Searching news...` -> `Reading webpage...` -> `Retrieving full article content...` -> `Verifying claims against retrieved evidence...` -> streamed cited answer.

### 8. Inspect Citations & Source Cards
Check numbered `[1]`, `[2]` citations in the response and expand source cards below the answer showing publisher, publication date, verification status badge, and HTTP vs Playwright extraction badge.

### 9. Change Research Modes
Toggle between **Automatic Research**, **Always Research**, and **Local Only** in **Settings**, click **Save Settings**, and verify the active mode pill updates cleanly without altering previous messages.

### 10. Restart Backend & 11. Restore an Old Conversation
- Press `Ctrl+C` in the Uvicorn terminal and re-run:
  ```powershell
  .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
  ```
- Refresh `http://localhost:5173`, click an earlier conversation in the left sidebar, and verify prior turns, tool activity badges, and source cards restore intact.

### Troubleshooting
- **Ollama Disconnected:** Ensure `ollama serve` is running on `http://localhost:11434` (`Invoke-RestMethod http://localhost:11434/api/tags`). Note: Saved conversations and **Settings** remain usable even if Ollama is temporarily offline.
- **Search Key Missing:** Set `BRAVE_SEARCH_API_KEY=...` in root `.env` or `backend/.env` and restart Uvicorn. Never put API keys in `frontend/`.
- **Chromium Missing (`browser_status: chromium_missing`):** Run `.\backend\.venv\Scripts\playwright.exe install chromium` from project root and restart Uvicorn.
- **SQLite / Server Errors:** Check rotating logs in `data/logs/local_news_ai.log`.

---

## Ruru Evolution Architecture (Part 02 Baseline & 12-Phase Plan)

### 1. Central Ruru & Persistent Srivan Identity
- **Single Source of Identity ([backend/app/core/identity.py](backend/app/core/identity.py) & [backend/app/config.py](backend/app/config.py))**:
  - `TwinIdentity` centralizes assistant name (`Ruru`), role (`Personal Cognitive Digital Twin`), user (`Srivan`), and primary purpose across backend services and prompts (`APP_NAME=Ruru`, `ASSISTANT_NAME=Ruru`, `ASSISTANT_ROLE=Personal Cognitive Digital Twin`, `DEFAULT_USER_NAME=Srivan` in `.env` / `.env.example`).
- **Persistent User Identity Retrieval**:
  - `ProfileManager.ensure_seeded()` ([backend/app/personalization/profile_manager.py](backend/app/personalization/profile_manager.py)) preserves any existing `personal_knowledge: user.name` row (`Srivan` in `data/local_news_ai.db`) and only seeds default `Srivan` on empty databases without overwriting user edits.
  - `MemoryManager.get_confirmed_user_name()` ([backend/app/personalization/memory_manager.py](backend/app/personalization/memory_manager.py)) fetches `user.name` on every new conversation, falling back to `get_configured_identity().user_name` if SQLite is unavailable.
- **Unified Prompt Architecture**:
  - `build_agent_system_prompt()` ([backend/app/agent/prompts.py](backend/app/agent/prompts.py)), `DEFAULT_SYSTEM_PROMPT` & `_prepare_messages()` via `ensure_unified_system_message()` ([backend/app/services/ollama_service.py](backend/app/services/ollama_service.py)), and `GROUNDING_REVIEW_SYSTEM_PROMPT` ([backend/app/research/grounding.py](backend/app/research/grounding.py)) all inject the single Ruru/Srivan identity block while keeping `local_only`, evidence-verification, and citation rules intact without duplicate system messages.
- **Unified Frontend Branding**:
  - `frontend/index.html`, `Sidebar.tsx`, `EmptyState.tsx`, `ChatInput.tsx`, `ChatMessages.tsx`, `BrandLogo.tsx`, `AnimatedIcons.tsx`, and `App.tsx` consistently present **Ruru — Personal Cognitive Digital Twin** while keeping `local-news-ai:` UUIDv5 session compatibility intact in `repository.py`.

### 2. Preserved Live Interactive UI Code Preview
- Implemented in [WebCodePreview.tsx](frontend/src/components/WebCodePreview.tsx), [MessageContent.tsx](frontend/src/components/MessageContent.tsx), [index.css](frontend/src/index.css), [prompts.py](backend/app/agent/prompts.py), and [ollama_service.py](backend/app/services/ollama_service.py) (`num_predict=3072`):
  - Automatically detects single-block `html`/`htm`/`svg` or combined `html` + `css` + `js`/`javascript` fenced responses and bundles them into one self-contained runnable document (`buildPreviewSrcDoc`).
  - Renders safely inside a restricted `<iframe sandbox="allow-scripts" srcDoc={...} />` with **Live Preview** and **Combined HTML** tabs, **Replay**, **Copy HTML**, **Expand** fullscreen view, and streaming status indicator.

### 3. Existing Database, PCI & Protection Summary (`data/local_news_ai.db`)
- **Applied Migrations (`schema_migrations`)**: `v1 initial_schema`, `v2 app_settings`, `v3 personal_cognitive_intelligence`, `v4 personal_knowledge_structure`, `v5 provenance_and_historical_intelligence`, `v6 domain_intelligence_profiles`, `v7 guided_cognitive_discovery` (`cognitive_discovery_sessions`, `cognitive_discovery_turns`, and `discovery_session_id` links on `profile_observations` and `profile_evidence`), `v8 personal_cognitive_model` (`pcm_versions`), `v9 continuous_learning_evolution` (`profile_update_jobs`, `learning_metrics`, `temporal_state`), `v10 cognitive_twin_decisions` (`decision_episodes`, `decision_predictions` for Cognitive Twin simulation and calibration), and `v11 skills_and_computer_control` (`skill_approval_requests`, `skill_audit_logs` for governed skills and Windows Local Companion auditing).
- **Guided Cognitive Discovery Engine (Part 05)**: `backend/app/personalization/discovery_engine.py` conducts adaptive, domain-aware, non-leading scenario dialogues and counterevidence probes—both naturally inside Ruru's chat (`AgentOrchestrator`) and via `/api/profile/discovery/sessions*` + **Cognitive Profile -> Discovery**—while keeping preferences, values, risk tolerance, reasoning/behavioral patterns, and provisional biases strictly separate until explicit user validation.
- **Domain Intelligence & Consolidation (Part 04)**: `backend/app/personalization/domain_taxonomy.py` defines canonical parent-child domains (`finance -> trading / stock_market / risk_management / portfolio_management`, `trading -> trading_strategies`, `ai_ml -> agentic_ai / llms / machine_learning / ai_application_development`, `technology -> software_engineering`, `business -> entrepreneurship / digital_marketing`, etc.) and `DomainConsolidationEngine` (`domain_consolidator.py`) reconciles explicit facts, historical insights, and observations with duplicate suppression, contradiction flagging, dynamic multi-evidence domain creation, and evidence-gated expertise promotion (`GET /api/profile/domains/{domain_id}`, `POST /api/profile/domains/consolidate`).
- **Backup & Reversible Cleanup (Part 03)**: `backend/app/db/backup.py` takes verified SQLite online backups (`PRAGMA integrity_check`) under `data/backups/`. `NonDestructiveCleanupService` (`backend/app/personalization/cleanup.py`) archives assistant-contaminated rows (`slug='identity'`, assistant news/topic summaries, inferred `identity.name` duplicates) and flags uncertain rows (`decision_bias`, null-provenance items) as `needs_review` with full reversibility via `POST /api/profile/records/{record_type}/{record_id}/restore`, while preserving `user.name = Srivan`, seeded hypotheses, and raw messages.
- **Provenance & Historical Intelligence (Part 03)**: `PatternExtractor`, `BiasClassificationEngine`, and `ProfileManager` strictly isolate user-origin statements from assistant/tool/system outputs and pure questions, keep risk tolerance/persistence/strong opinions distinct from cognitive biases, and power resumable batch ingestion (`POST /api/profile/ingestion/run`) + FTS5 historical recall (`GET /api/profile/history/search`).
- **UUIDv5 Backward Compatibility**: `normalize_session_to_uuid()` in `backend/app/db/repository.py` retains its `local-news-ai:` namespace seed so all historical conversations and session IDs continue resolving identically.

### 4. Implemented Capability: Guided Cognitive Discovery (Part 05)
Guided Cognitive Discovery allows Srivan to initiate interactive cognitive discovery sessions directly in chat or inside **Cognitive Profile -> Discovery** (integrated into existing PCI modules rather than a separate quiz app):
- **`MemoryManager` & `ProfileManager`**: Supply Srivan's domain profiles, existing confirmed/tentative traits, and historical counterexamples before generating discovery questions.
- **`BiasClassificationEngine` & `GuidedDiscoveryEngine`**: Analyze Srivan's natural-language explanations, generate adaptive domain-specific decision scenarios and counterevidence probes without revealing bias labels, and distinguish genuine cognitive/decision biases from domain preferences, personal values, risk tolerance, behavioral patterns, and reasoning style.
- **`ProfileValidator` & Persistent Discovery Lifecycle**: Keep every newly discovered bias hypothesis strictly `tentative` and provisional across turns, support pause/resume/complete/cancel across restarts (`cognitive_discovery_sessions` / `cognitive_discovery_turns`), and let Srivan confirm, reject, correct, scope to a domain, or request deeper investigation.

### 5. Updated 12-Phase Ruru Architecture Roadmap
1. **Part 01 — Foundation & Architecture Audit**: Repository, database, prompt, identity, and PCI gap audit. *(Completed)*
2. **Part 02 — Ruru Identity Unification & Persistent User Identity**: Central Ruru/Srivan identity, prompt unification, frontend branding, Web Preview preservation, and extraction identity guard. *(Completed)*
3. **Part 03 — Extraction Hygiene & Historical Conversation Memory**: Verified SQLite online backup, reversible non-destructive cleanup (`archived`/`needs_review`), provenance-isolated extraction, SQLite FTS5 indexing, and resumable batch historical ingestion. *(Completed)*
4. **Part 04 — Domain Intelligence & Personal Knowledge Consolidation**: Canonical parent-child domain hierarchy, strict interest/learning/knowledge/practical/professional/expertise separation, duplicate & contradiction guards, dynamic domain creation, and domain-scoped retrieval (`domain_profiles`, schema v6). *(Completed)*
5. **Part 05 — Guided Cognitive Discovery Engine**: Interactive natural-language scenario dialogues & counterevidence probing integrated with `BiasClassificationEngine`, `ProfileValidator`, `ProfileManager`, `MemoryManager`, and `AgentOrchestrator` (`cognitive_discovery_sessions`, schema v7). *(Completed)*
6. **Part 06 — Personal Cognitive Model (PCM) & Cognitive Profile Consolidation *(Completed)***: Hierarchical Level 1 (General 6-dimension) & isolated Level 2 (Domain-Specific) versioned model synthesis (`pcm_consolidator.py`), SQLite `pcm_versions` (`v8`), `/api/profile/pcm*` diff/consolidation APIs, and CognitiveProfileModal `Cognitive Model (vN)` tab.
7. **Part 07 — Continuous Learning, Memory Evolution & Qwen3.5:4B Integration *(Completed)***: `qwen3.5:4b` primary runtime (`OLLAMA_ENABLE_THINKING=false`, explicit non-silent fallback `qwen2.5:7b`), schema `v9`, prioritised post-turn triage, cross-turn paraphrase deduplication, honest `seeded_hypothesis` provisional placement in PCM, temporal aging/evolution, concurrent worker locking, `/api/profile/learning/pause|resume|retry-failed`, and learning telemetry.
8. **Part 08 — Personalised Reasoning & Adaptive Communication Engine *(Completed)***: Task-intent classification (`identity_recall`, `coding_or_debugging`, `decision_or_strategy`, `conceptual_learning`, `current_news_or_fact`, `general_chat`), PCM-grounded reasoning depth/style adaptation, Constructive Disagreement checklist, irrelevant-memory suppression, epistemic validation (`GET /api/profile/reasoning/preview`), and `orchestrator.py` integration.
9. **Part 09 — Cognitive Twin & Decision Prediction *(Completed)***: Structured `decision_episodes` & `decision_predictions` (`v10`), `CognitiveTwinEngine` (`simulate_decision`, `compare_prediction_to_actual`, `get_calibration_metrics`), natural chat simulation triggers, and `/api/profile/twin/*` endpoints.
10. **Part 10 — Skills Expansion & Windows Local Companion Control *(Completed)***: Governed `SkillRegistry` & `SkillGovernanceEngine` (`v11`), workspace-sandboxed FS tools, allowlisted dev tools (`shell=False`), data analysis, productivity drafts, loopback-only token-authenticated `WindowsLocalCompanion` (`127.0.0.1:8765`), explicit approval gating, audit logging, and Emergency Stop (`/api/skills*`).
11. **Part 11 — Ruru Cognitive Dashboard *(Completed)***: Extended `CognitiveProfileModal.tsx` with **Memory Explorer** (FTS5 historical search & record restoration), **Cognitive Twin** (episodes, simulations, actual comparisons & calibration metrics), and **Skills & OS Control** (skill catalog, pending approvals, audit logs & Emergency Stop).
12. **Part 12 — Comprehensive Evaluation & Benchmarking *(Completed)***: Automated deterministic suite (`test_part12_evaluation_benchmark.py` covering Categories A–H, End-to-End Scenarios 1–6, and Part 11 REST routes) plus gated live `qwen3.5:4b` vs `qwen2.5:7b` hardware comparison benchmark (`RUN_LIVE_TESTS=1`).
