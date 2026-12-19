# RURU — COMPLETE 12-PHASE APPLICATION & ARCHITECTURE AUDIT

**Audit Date:** 2026-12-19  
**Audit Scope:** Full-stack independent technical audit of Ruru across Phases 01–12 plus cross-cutting runtime, database, security, research, preview, hardware, and future computer-control readiness.  
**Authoritative Source Inspected:** Live repository at `c:\Users\sriva\OneDrive\Desktop\Bridgelabz\AGENTIC`, live read-only SQLite database `data/local_news_ai.db`, pre-Part 03 backup `data/backups/local_news_ai_pre_part03_20261218_121201.db`, live backend (`http://127.0.0.1:8000`), live frontend (`http://127.0.0.1:5173`), and local Ollama daemon (`qwen3.5:4b`, `qwen2.5:7b`).  
**Audit Rule Compliance:** Strictly read-only inspection against source code, tests, configs, and live database. Zero application source files, configurations, schemas, or user records were modified during this audit.

---

## 1. Executive Summary

Ruru has progressed well beyond the early Parts 01–06 snapshot referenced in legacy notes: the repository now contains implementations spanning **Parts 01 through 12**, SQLite schema migrations **v1 through v11** (24 relational ORM tables plus `messages_fts`), **69 FastAPI endpoints** across 9 routers, **16 backend test modules** (70 deterministic tests passing, 6 gated live Ollama/network tests passing when `RUN_LIVE_TESTS=1`), and a **10-tab React/TypeScript Cognitive Dashboard** inside `CognitiveProfileModal.tsx` alongside the **Live Interactive UI Code Preview** (`WebCodePreview.tsx`).

**Verdict: B — Good foundation with corrections.**  
The modular monolith architecture (FastAPI + SQLAlchemy 2.x async + SQLite/WAL + React/Vite + Ollama) is fundamentally sound and **does not require a rewrite**. Core Parts 01–09 and Part 11 operate solidly end-to-end. However, significant **P1/P2 integration, security, and dependency defects** affect **Part 10 (Agent-to-Skill integration, workspace write/delete scope, missing `Pillow` screenshot dependency, and single global timeout override)**, **SQLite FTS5 update triggers**, **frontend modularity/ErrorBoundary gaps**, and **4 GB VRAM (`RTX 3050`) resource contention** when running `qwen3.5:4b` at `num_ctx=8192`.

---

## 2. Complete Repository Inventory

Excluding generated dependencies and build artifacts (`.venv/`, `node_modules/`, `dist/`, `__pycache__/`, `.git/`):

| Area | Key Files |
|---|---|
| **Root Config & Docs** | `.env`, `.env.example`, `.gitignore`, `README.md` |
| **Backend Core & Config** | `backend/requirements.txt`, `backend/app/config.py`, `backend/app/main.py`, `backend/app/dependencies.py`, `backend/app/core/{errors.py,identity.py,logging_config.py,resilience.py}` |
| **Backend Database** | `backend/app/db/{backup.py,database.py,migrations.py,models.py,repository.py,settings_repository.py}` |
| **Agent Engine** | `backend/app/agent/{agent_models.py,execution_context.py,orchestrator.py,prompts.py,tool_executor.py,tool_registry.py}` |
| **Ollama LLM Service** | `backend/app/services/ollama_service.py` |
| **Research & Browser** | `backend/app/research/{brave_search.py,browser_reader.py,dates.py,free_search.py,grounding.py,models.py,open_sources.py,policy.py,quality.py,safety.py,store.py,weather.py,webpage_reader.py}` |
| **Tools & Skills** | `backend/app/tools/{research_tools.py,system_tools.py}`, `backend/app/skills/{data_tools.py,dev_tools.py,fs_tools.py,governance.py,productivity_tools.py}`, `backend/app/companion/service.py` |
| **Personal Cognitive Intelligence (PCI)** | `backend/app/personalization/{bias_classifier.py,cleanup.py,cognitive_twin.py,discovery_engine.py,domain_consolidator.py,domain_taxonomy.py,explicit_fact_extractor.py,historical_ingestion.py,initial_profile.json,learning_manager.py,memory_manager.py,pattern_extractor.py,pcm_consolidator.py,personalizer.py,profile_manager.py,schemas.py,validator.py}` |
| **API Routers & Schemas** | `backend/app/routers/{agent.py,chat.py,conversations.py,health.py,ollama.py,profile.py,search.py,settings.py,skills.py}`, `backend/app/schemas/{chat.py,conversations.py,ollama.py,settings.py}` |
| **Backend Test Suite (16 files)** | `test_agent_research_browser.py`, `test_config_errors_logging.py`, `test_database_and_settings.py`, `test_live_qwen_e2e.py`, `test_part03_hygiene_and_history.py`, `test_part04_domain_intelligence.py`, `test_part05_guided_discovery.py`, `test_part06_pcm.py`, `test_part07_continuous_learning.py`, `test_part08_personalised_reasoning.py`, `test_part09_cognitive_twin.py`, `test_part10_skills_and_companion.py`, `test_part12_evaluation_benchmark.py`, `test_pci.py`, `test_ruru_identity.py`, `test_timezone_and_reliability.py` |
| **Frontend Application** | `frontend/{index.html,package.json,tsconfig.json,vite.config.ts}`, `frontend/src/{App.tsx,index.css,main.tsx}`, `frontend/src/services/api.ts`, `frontend/src/types/chat.ts`, `frontend/src/components/{AnimatedIcons.tsx,BrandLogo.tsx,ChatInput.tsx,ChatMessages.tsx,CognitiveProfileModal.tsx,EmptyState.tsx,HeaderBar.tsx,MessageContent.tsx,SettingsModal.tsx,Sidebar.tsx,ToolWidgets.tsx,WeatherWidget.tsx,WebCodePreview.tsx}` |
| **Data & Backups** | `data/local_news_ai.db` (+ `-wal`/`-shm`), `data/backups/local_news_ai_pre_part03_20261218_121201.db`, `data/logs/local_news_ai.log` |

---

## 3. Verified Architecture Diagram

```mermaid
flowchart TB
    UI["React + TS + Vite Frontend<br/>App.tsx / ChatMessages / WebCodePreview<br/>CognitiveProfileModal (10 tabs) / SettingsModal"]
    API["FastAPI Application (main.py)<br/>CORS + Security Headers + Sanitized Error Handlers"]

    subgraph Routers["REST & SSE Routers (69 endpoints)"]
        R_CHAT["/api/chat & /api/agent/chat (SSE)"]
        R_CONV["/api/conversations"]
        R_PROF["/api/profile/* (Facts, Domains, Discovery, PCM, Twin, Learning)"]
        R_SKILLS["/api/skills/* (Catalog, Approvals, Audit, Execute, Emergency Stop)"]
        R_SYS["/api/health, /api/diagnostics, /api/ollama/*, /api/settings, /api/search/status"]
    end

    subgraph Orchestration["Agent & Cognition Layer"]
        ORCH["AgentOrchestrator<br/>(6 research/system tools ONLY via get_tool_registry)"]
        DISCO["GuidedDiscoveryEngine"]
        TWIN["CognitiveTwinEngine"]
        PERS["ResponsePersonalizer<br/>(TaskIntent + PCM + Constructive Disagreement)"]
        PCM["PersonalCognitiveModelEngine"]
        LEARN["LearningManager Async Worker<br/>(Post-turn triage, historical ingestion, dirty PCM)"]
        GOV["SkillGovernanceEngine<br/>(20 skills via build_full_skill_registry — REST only!)"]
        COMP["WindowsLocalCompanion<br/>(In-process Win32/PS adapter, internal token auth)"]
    end

    subgraph Execution["Tooling, Research & Persistence"]
        RES["Research: FreeSearch / Brave / WebpageReader / Playwright BrowserReader (SSRF-guarded)"]
        OLL["OllamaService (qwen3.5:4b primary, qwen2.5:7b explicit fallback, think=false)"]
        DB["SQLite WAL + FTS5 (DatabaseManager + Migrations v1–v11, 24 ORM tables)"]
    end

    UI -->|"HTTP + SSE"| API
    API --> Routers
    R_CHAT --> ORCH
    ORCH --> PERS
    ORCH --> DISCO
    ORCH --> TWIN
    ORCH --> RES
    ORCH --> OLL
    ORCH -->|"Post-turn enqueue"| LEARN
    ORCH -->|"SessionContextManager / Repository"| DB
    R_PROF --> PERS
    R_PROF --> DISCO
    R_PROF --> TWIN
    R_PROF --> PCM
    R_PROF --> LEARN
    LEARN --> OLL
    LEARN --> PCM
    LEARN --> DB
    R_SKILLS --> GOV
    GOV --> COMP
    GOV --> DB
```

**Critical Architectural Observation:** Notice the split between `ORCH` (`get_tool_registry()` -> 6 tools) and `GOV` (`get_skill_governance()` -> 20 skills). Ruru's chat orchestrator currently cannot invoke Part 10 workspace/dev/data/productivity/companion skills directly.

---

## 4. All 12 Phase Assessments

1. **Part 01 — Foundation & Architecture:** FastAPI + React + SQLite async monolith with `DatabaseManager`, `Settings` (Pydantic), `dependencies.py` DI, and clean separation of concerns. No circular runtime imports (circular refs guarded via `TYPE_CHECKING`). **Verdict: Fully implemented and verified.**
2. **Part 02 — Identity & Persistent Memory:** `backend/app/core/identity.py` centralizes `Ruru` / `Srivan` / `Personal Cognitive Digital Twin`. `ensure_unified_system_message` prevents dual system prompts and enforces identity boundaries. Live DB stores `user.name = Srivan` (`explicit_user_statement`, `user_confirmed`) while archiving inferred duplicate `identity.name`. **Verdict: Fully implemented and verified.**
3. **Part 03 — Historical Conversation Intelligence:** `historical_ingestion.py` implements batched resumable ingestion (`ConversationIngestionCheckpointORM`, `HistoricalIngestionRunORM`), strict `source_role == "user"` filtering, reversible cleanup (`NonDestructiveCleanupService` + `/api/profile/records/{type}/{id}/restore`), and FTS5 message search (`messages_fts`). **Gap:** `messages_fts` has `AFTER INSERT` and `AFTER DELETE` triggers, but no `AFTER UPDATE` trigger. **Verdict: Implemented, partially verified (live DB currently shows 0 `conversation_insights` rows and 1 completed ingestion run; unit tests pass).**
4. **Part 04 — Personal Knowledge & Domain Intelligence:** `domain_taxonomy.py` and `domain_consolidator.py` enforce canonical hierarchy (`finance -> trading`, `ai_ml -> agentic_ai`, `technology -> software_engineering`), separate `interest` / `learning_study` / `theoretical_knowledge` / `practical_experience` / `professional_experience` / `expertise`, detect duration contradictions, and prevent unpunctuated location leakage (`_LOCATION_PATTERN`). **Verdict: Fully implemented and verified.**
5. **Part 05 — Guided Cognitive Discovery:** `discovery_engine.py` handles start/pause/resume/complete/cancel lifecycle across chat and REST `/api/profile/discovery/sessions*`, rejects leading/bias-revealing phrasing via `_sanitize_question` / `_BIAS_LABEL_LEAK_RE`, stores candidate hypotheses as `tentative`, and preserves counterevidence until user validation. Live DB currently has `0` discovery sessions executed by user. **Verdict: Implemented, partially verified (unit & mocked API tests verified; zero live user discovery sessions recorded yet).**
6. **Part 06 — Personal Cognitive Model (PCM):** `pcm_consolidator.py` synthesizes hierarchical Level 1 (6 general dimensions) + Level 2 (isolated per-domain profiles) into versioned `pcm_versions` (live DB at `v12`). Confirmed fix: `seeded_hypothesis` records stay strictly in `provisional_hypotheses` and never promote to `validated_items` without >=2 independent non-seeded supporting items. **Verdict: Fully implemented and verified.**
7. **Part 07 — Continuous Learning & `qwen3.5:4b`:** Default model switched to `qwen3.5:4b` with `enable_thinking=False`; explicit fallback `qwen2.5:7b` configured cleanly without silent switching. `LearningManager` uses priority queue (`priority` 1/2/3), `asyncio.Lock` serialization, paraphrase deduplication (`SequenceMatcher >= 0.88`), temporal aging (`refresh_temporal_aging`), pause/resume/retry controls, and `learning_metrics`. **Minor Gap:** Discovery & Twin fast-return paths in `orchestrator.py` skip `learning_manager.enqueue_and_trigger`. **Verdict: Fully implemented and verified.**
8. **Part 08 — Personalised Reasoning & Adaptive Communication:** `personalizer.py` classifies `TaskIntent` (`identity_recall`, `coding_or_debugging`, `decision_or_strategy`, `conceptual_learning`, `current_news_or_fact`, `general_chat`), suppresses non-name personal trivia on pure conceptual prompts, activates Constructive Disagreement rules on absolute claims, sanitizes diagnostic overclaims (`validate_personalised_response`), and exposes `GET /api/profile/reasoning/preview`. Verified live with `qwen3.5:4b`. **Verdict: Fully implemented and verified.**
9. **Part 09 — Cognitive Twin & Decision Prediction:** `cognitive_twin.py` and schema `v10` (`decision_episodes`, `decision_predictions`) implement structured episode tracking, non-factual simulation (`is_prediction_not_fact=True`), uncertainty + historical example citation, actual comparison (`prediction_error`, `calibration_match`), calibration gap computation, and natural chat routing (`is_cognitive_twin_simulation_query`). Live DB currently has 0 episodes/predictions; verified via deterministic suite and REST API. **Verdict: Implemented, partially verified (deterministic + API tests pass; no live Ollama twin simulation logged yet).**
10. **Part 10 — Skills, AI Agents & Computer Control:** Schema `v11` (`skill_approval_requests`, `skill_audit_logs`), `SkillGovernanceEngine`, workspace FS/dev/data/productivity skills, and loopback-only token-authenticated `WindowsLocalCompanion` exist and pass unit/REST tests. **However:** (a) skills are **not** wired into `AgentOrchestrator` (`ToolRegistry` still holds only 6 tools); (b) `fs_write_file`/`fs_edit_file` default `requires_approval=False` while `skills_workspace_root` defaults to `PROJECT_ROOT` (allowing modification of backend `.py` or `data/*.db`); (c) `Pillow` (`PIL.ImageGrab`) is missing in `.venv`, yet `companion_screenshot` advertises `available: true`; (d) `WindowsLocalCompanion` runs in-process rather than as a standalone companion listener on port `8765`; (e) `ToolExecutor` overrides per-skill `timeout_seconds` and ignores `retry_policy`. **Verdict: Implemented but unreliable / partially integrated (REST works, conversational agent integration & safety tightening incomplete).**
11. **Part 11 — Cognitive Dashboard:** `CognitiveProfileModal.tsx` integrates 10 working tabs (`Identity & Facts`, `Cognitive Model`, `Domains`, `Memory Explorer`, `Cognitive Twin`, `Discovery`, `Patterns & Biases`, `Skills & OS`, `Learning Queue`, `History`). Verified live at `http://127.0.0.1:5173` via headless Playwright with 0 console errors and 0 HTTP errors. **Structural Debt:** `CognitiveProfileModal.tsx` is a 2,566-line (119 KB) monolith and there is no top-level React `ErrorBoundary`. **Verdict: Fully implemented and verified (with maintainability debt).**
12. **Part 12 — Evaluation, Quality & Optimisation:** `test_part12_evaluation_benchmark.py` executes automated verification across memory, domain isolation, bias hygiene, PCM, adaptive reasoning, twin calibration, skills security, and live `qwen3.5:4b` vs `qwen2.5:7b` hardware comparison. **Remaining Gaps:** Automated test suites do not benchmark visual UI computer control or live multi-turn streaming throughput under 4 GB VRAM swap load, and several dependencies for future UI automation (`Pillow`, `pywinauto`, `pyautogui`) are absent. **Verdict: Implemented, partially verified.**

---

## 5. Backend, Frontend & API Inventory Audit

- **Backend Routers (69 endpoints total):**
  - `agent.py` (2): `GET /api/agent/tools`, `POST /api/agent/chat` (SSE)
  - `chat.py` (1): `POST /api/chat` (SSE / JSON)
  - `conversations.py` (5): CRUD + cascade delete under `/api/conversations`
  - `health.py` (2): `GET /api/health`, `GET /api/diagnostics`
  - `ollama.py` (2): `GET /api/ollama/status`, `GET /api/ollama/models`
  - `profile.py` (44): Profile summary, domains, knowledge CRUD, observations CRUD/patch, feedback, learning status/process/pause/resume/retry, history search, ingestion status/run, cleanup/restore, discovery sessions/answer/control/validate, PCM views/versions/compare/consolidate/status, reasoning preview, and Cognitive Twin episodes/predictions/simulate/compare/calibration.
  - `search.py` (1): `GET /api/search/status`
  - `settings.py` (3): `GET`, `PATCH`, `POST /reset` under `/api/settings`
  - `skills.py` (9): Catalog, companion status, audit logs, approvals CRUD/decision, execute, emergency-stop, emergency-reset.
- **API / Naming Quirks Observed:**
  - `/api/diagnostics` reports free search health under the JSON key `"brave"` with `"api_key_configured": true` even when `SEARCH_PROVIDER=free` and `BRAVE_SEARCH_API_KEY` is empty.
  - `/api/skills` exposes `20` tools/skills while `/api/agent/tools` exposes `6`.
- **Frontend Audit:**
  - `tsc --noEmit` + `vite build` passes cleanly (`dist/assets/index-CfLgUYs6.js` = `385.77 kB`).
  - `App.tsx` cleanly handles SSE frames (`start`, `status`, `token`, `replace_content`, `sources`, `done`, `error`), `AbortController` cancellation, and session persistence.
  - **Defect:** `main.tsx` mounts `<App />` without a React `ErrorBoundary`; a rendering exception inside any widget/tab crashes the whole app tree.
  - **Maintainability:** `CognitiveProfileModal.tsx` (~2,566 lines, 119 KB) and `index.css` (~59 KB) concentrate 10 distinct feature panels into one file.

---

## 6. Database, Migrations & Discrepancy Reconciliation

### Schema & Integrity Verification
- Live database: `C:\Users\sriva\OneDrive\Desktop\Bridgelabz\AGENTIC\data\local_news_ai.db` (`970,752` bytes, `PRAGMA integrity_check = ok`, `PRAGMA journal_mode = wal`, `PRAGMA foreign_keys = ON`, schema version `11`, migrations `[1..11]` applied).
- Authoritative counts in live DB (`2026-12-19`): `conversations: 1`, `messages: 17`, `message_sources: 29`, `personal_knowledge: 16`, `profile_observations: 13`, `profile_evidence: 32`, `domain_profiles: 24`, `pcm_versions: 12`, `profile_versions: 33`, `profile_update_jobs: 8` (`completed`), `decision_episodes: 0`, `decision_predictions: 0`, `cognitive_discovery_sessions: 0`, `skill_approval_requests: 0`, `skill_audit_logs: 0`.
- Backup DB: `data/backups/local_news_ai_pre_part03_20261218_121201.db` (`221,184` bytes, migrations `[1..4]`, `integrity = ok`). Testing a disposable copy confirmed clean non-destructive migration `v4 -> v11` preserving all `2` conversations, `26` messages, and `14` personal knowledge records.
- SQLite FTS5 trigger test on disposable DB: `AFTER DELETE` trigger successfully cleaned FTS rows upon `ConversationRepository.delete_conversation` (`FTS_BEFORE_DELETE: 1 -> FTS_AFTER_CASCADE_DELETE: 0`). However, no `AFTER UPDATE` trigger exists on `messages.content`.

### Historical Discrepancy Reconciliation (Part 03 vs Part 06 vs Current Live DB)
- Earlier Part 03 backup (`local_news_ai_pre_part03_20261218_121201.db`) records 2 early test conversations (`760c1f7a-ddcd-435d-8e95-2269333afca3` and `f51f2ba0-3748-4822-9b28-11a0044bcbf5`, both titled `"whats your name"`), totaling `26` messages prior to Part 03 edits.
- Those 2 smoke-test conversations were legitimately deleted via `DELETE /api/conversations/{id}` during interactive Part 03–06 UI testing (logs confirm `760c1f7a` and `f51f2ba0` sessions on `2026-12-18`), while `user.name = Srivan` and profile snapshots remained preserved in `personal_knowledge` and `profile_versions`.
- Current live DB (`data/local_news_ai.db`) contains 1 subsequent conversation (`fdc80bfe-0ee9-4e1f-8e0e-71e4344e7cd4`, `"whats your name and whats my name"`, `17` messages). There is **no uncommanded corruption or silent database replacement**; `data/local_news_ai.db` is the single authoritative database.

---

## 7. Hardware, Ollama & `qwen3.5:4b` Evaluation

### Actual Verified Hardware
- **OS:** Windows (`win32`)
- **System RAM:** 16 GB (`16,327,831,552` bytes)
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` — **4,096 MiB VRAM** (`~2,747 MiB` free / `1,216 MiB` used at audit time)
- **Disk (`C:`):** `604.6 GB` total, `259.6 GB` free
- **Ollama Live State (`ollama ps`):** `qwen3.5:4b` loaded with `CONTEXT 8192` occupies **`5.0 GB`** memory, forcing a **`62% CPU / 38% GPU` split** on the 4 GB RTX 3050.

### Observed Live Model Comparison (`test_part12_evaluation_benchmark.py`, `RUN_LIVE_TESTS=1`)
| Check | `qwen3.5:4b` (Primary, `think=false`) | `qwen2.5:7b` (Fallback) |
|---|---|---|
| Identity Recall (`Ruru` + `Srivan`) | **3,633.5 ms** (`ok=true`) | 15,265.0 ms* (`ok=true`) |
| Structured JSON Classification | **1,320.4 ms** (`ok=true`) | 1,267.6 ms (`ok=true`) |
| Native Tool Calling (`calculate`) | **2,901.4 ms** (`tool_called=true`) | 2,334.7 ms (`tool_called=true`) |

*\*First `qwen2.5:7b` call includes model swap latency into 4 GB VRAM after unloading `qwen3.5:4b`.*  
**Finding:** `qwen3.5:4b` handles Ruru's tool schemas, structured JSON, identity adherence, and constructive disagreement cleanly when `think=false` (`OLLAMA_ENABLE_THINKING=false`). However, `num_ctx=8192` (`ollama_service.py` line 324 & 416) exceeds 4 GB VRAM and triggers CPU offloading (62% CPU), slowing multi-step research and background extraction. Moreover, `qwen3.5:4b` without vision/VLM UI grounding cannot independently verify arbitrary Windows screenshots cleanly without multimodal support or Win32 accessibility trees.

---

## 8. Research, Browser, Live Preview, Security & Reliability Audit

### Research & Playwright Browser Fallback
- Safe SSRF layer (`safety.py`) validates scheme (`http`/`https`), rejects embedded credentials, private/loopback/link-local/IPv4-mapped IPv6 literals, and re-validates DNS resolution IPs via `socket.getaddrinfo`.
- `BrowserReader` (`browser_reader.py`) cleanly solves Windows `SelectorEventLoop` incompatibility (`uvicorn --reload`) via a dedicated `ProactorEventLoop` worker thread, enforces subresource caps (`60`), redirect caps (`5`), and read-only extraction.
- **Minor Bug (`policy.py`):** `CURRENT_FACT_RE` matches generic words (`now`, `rate`, `score`) unconditionally, causing `AgentOrchestrator` Guard 1 to sometimes force web search even after `get_current_datetime` already answered a local date/time query (`research_store.search_calls_used == 0`).

### Live Interactive UI Code Preview (`WebCodePreview.tsx`)
- Detects `html`/`htm`/`svg` plus companion `css`/`js`/`javascript` fenced blocks and renders inside `<iframe sandbox="allow-scripts" srcDoc={...} />` (no `allow-same-origin` -> isolated opaque origin, preventing access to parent React DOM/`localStorage`).
- **Security Gap:** `buildPreviewSrcDoc()` strips relative local `<link>`/`<script src>` tags, **but does not inject a `<meta http-equiv="Content-Security-Policy">` tag**, meaning AI-generated HTML/JS could still attempt outbound `fetch()` or load external HTTPS `<script src>` CDNs inside the iframe.

### Security & Computer-Control Readiness
- **CORS:** Restricted to explicit local origins (`http://localhost:5173`, `http://127.0.0.1:5173`), `allow_credentials=False`.
- **Error Sanitization & Log Redaction:** `errors.py` & `logging_config.py` strip Windows/POSIX paths, SQLite internals, and query/API tokens. **Gap:** `companion_auth_token` (if manually configured) is not passed to `configure_logging(..., extra_secrets=...)` in `main.py`, and `.env.example` omits `COMPANION_*` / `SKILLS_WORKSPACE_ROOT` keys.
- **CRITICAL Part 10 Sandbox Exposure:** `config.py` defaults `skills_workspace_root = str(PROJECT_ROOT)` while `fs_write_file` and `fs_edit_file` have `risk_level="moderate"` and `requires_approval=False`, and `fs_tools.py` `_BLOCKED_SEGMENTS` blocks `.git`/`.venv`/`node_modules`/`__pycache__`/`.env*` **but does NOT block `data/` (`local_news_ai.db`) or `backend/app/` source code**! If wired to Qwen or invoked via `/api/skills/execute`, unapproved `fs_write_file`/`fs_edit_file` calls could overwrite backend Python code or corrupt `data/local_news_ai.db`.
- **Companion Architecture:** `WindowsLocalCompanion` is currently an in-process adapter inside FastAPI (no separate localhost daemon/IPC server running on port 8765), `Pillow` is missing in `.venv` despite `available=true` on `companion_screenshot`, and `pywinauto`/`pyautogui` are absent for Windows UI Automation / mouse / keyboard actions.

---

## 9. Complete 12-Phase Maturity Matrix

| Phase | Actual Status | Existing Backend / Frontend | DB Support | Verification Evidence | Known Defects |
|---|---|---|---|---|---|
| **01. Foundation & Architecture** | **1. Fully implemented & verified** | `main.py`, `config.py`, `dependencies.py`, `App.tsx` | `v1–v2` | 70 unit tests + `tsc` + `vite build` | Missing `ErrorBoundary` in `main.tsx` |
| **02. Identity & Persistent Memory** | **1. Fully implemented & verified** | `identity.py`, `prompts.py`, `explicit_fact_extractor.py`, `profile_manager.py` | `v3–v4` | `test_ruru_identity` + live DB `user.name=Srivan` | None critical |
| **03. Historical Intelligence** | **2. Implemented, partially verified** | `historical_ingestion.py`, `cleanup.py`, `memory_manager.py` | `v5` + `messages_fts` | `test_part03_hygiene_and_history` + FTS delete test | Missing `AFTER UPDATE` FTS5 trigger; 0 live insights extracted |
| **04. Domain Intelligence** | **1. Fully implemented & verified** | `domain_taxonomy.py`, `domain_consolidator.py` | `v6` (`domain_profiles`) | `test_part04_domain_intelligence` + 24 live domains | None critical |
| **05. Guided Cognitive Discovery** | **2. Implemented, partially verified** | `discovery_engine.py`, `CognitiveProfileModal` Discovery tab | `v7` | `test_part05_guided_discovery` + UI render | Discovery turn skips `LearningManager` enqueue; 0 live sessions run |
| **06. Personal Cognitive Model** | **1. Fully implemented & verified** | `pcm_consolidator.py`, `CognitiveProfileModal` PCM tab | `v8` (`pcm_versions`) | `test_part06_pcm` + live PCM `v12` | None critical |
| **07. Continuous Learning & Qwen3.5** | **1. Fully implemented & verified** | `learning_manager.py`, `ollama_service.py` | `v9` (`learning_metrics`) | `test_part07_continuous_learning` + live `qwen3.5:4b` | `num_ctx=8192` causes 62% CPU offload on 4GB VRAM |
| **08. Personalised Reasoning** | **1. Fully implemented & verified** | `personalizer.py`, `orchestrator.py`, `/reasoning/preview` | Uses `v8–v9` | `test_part08_personalised_reasoning` (incl. live `qwen3.5:4b`) | `CURRENT_FACT_RE` over-triggers Guard 1 search on `date/time` |
| **09. Cognitive Twin** | **2. Implemented, partially verified** | `cognitive_twin.py`, Twin tab & chat routing | `v10` (`decision_*`) | `test_part09_cognitive_twin` + API + UI | 0 live episodes/predictions; skips `LearningManager` |
| **10. Skills & Computer Control** | **4. Implemented, unreliable / partial** | `skills/*`, `companion/service.py`, `routers/skills.py` | `v11` (`skill_*`) | `test_part10_skills_and_companion` + REST | Not wired to `AgentOrchestrator`; `fs_write` unapproved on `PROJECT_ROOT`; `PIL` missing |
| **11. Cognitive Dashboard** | **1. Fully implemented & verified** | `CognitiveProfileModal.tsx` (10 tabs), `api.ts`, `chat.ts` | Reads `v1–v11` | `vite build` + Playwright DOM check (0 errors) | 2,566-line UI monolith |
| **12. Evaluation & Optimisation** | **2. Implemented, partially verified** | `test_part12_evaluation_benchmark.py` | Uses all | 70 deterministic + live `qwen3.5:4b` vs `qwen2.5:7b` | No UI-control benchmark; no VLM/GUI evaluation yet |

---

## 10. Architecture Quality Assessment

| Dimension | Verdict | Assessment & Recommended Improvement |
|---|---|---|
| **Separation of Concerns** | Strong (with one UI monolith) | Clean backend layering (`routers -> services/engines -> db`); split `CognitiveProfileModal.tsx` into modular tab components. |
| **Modularity** | Good | Clean packages (`agent`, `personalization`, `research`, `skills`, `companion`, `db`); needs unified bridge between `ToolRegistry` and `SkillGovernanceEngine`. |
| **Dependency Management** | Good (Minor gaps) | Clean `lru_cache` singletons scoped by DB path in `dependencies.py`; add `Pillow` to `requirements.txt` if screenshot support is required. |
| **Database & Integrity** | Very Strong | Async SQLAlchemy + WAL + FK `ON DELETE CASCADE` + 11 idempotent migrations (`v4->v11` upgrade verified cleanly). Add `AFTER UPDATE` FTS5 trigger. |
| **Model Independence** | Strong | Deterministic extractors, PCM, domain consolidator, twin fallback, and FTS retrieval all function cleanly offline/without LLM. |
| **Agent Extensibility** | Good | `AgentOrchestrator` already uses abstract `ToolRegistry` + `ToolExecutor`; extending it to gated `SkillGovernanceEngine` requires no core rewrite. |
| **Security Architecture** | Mixed (Strong Web, Gaps in OS) | Web SSRF protection is strong; Part 10 FS sandbox & preview CSP need hardening (`data/`/`backend/` write protection + approval gating + iframe CSP). |
| **Performance** | Acceptable (Hardware-bound) | `qwen3.5:4b` responds in `1.3s–3.6s` on short turns (`think=false`), but `num_ctx=8192` splits 62% onto CPU RAM on 4 GB RTX 3050. |

**Can the existing Ruru architecture support all 12 phases without a fundamental rewrite?**  
**Yes.** The modular monolith, SQLite WAL + additive migrations, `ToolRegistry`/`SkillGovernanceEngine` abstraction, and three-layer `MemoryManager` + `PCM` architecture cleanly support full evolution into a secure Windows personal computer agent without introducing microservices or changing databases/frameworks.

---

## 11. Test Execution Report (Observed During This Audit)

| Check | Scope & Condition | Observed Outcome | Classification |
|---|---|---|---|
| `cd backend; .\.venv\Scripts\python.exe -m unittest discover -s tests -v` | All 16 backend test modules (`RUN_LIVE_TESTS` unset) | **70 tests run, 0 failures, 0 errors, 6 skipped** (109.28s) | **1. Passed** (deterministic) / **3. Skipped** (6 live tests) |
| `RUN_LIVE_TESTS=1` `tests.test_part08_personalised_reasoning tests.test_part12_evaluation_benchmark` | Live Ollama `qwen3.5:4b` & `qwen2.5:7b` on disposable temp DBs | **6 tests run, 0 failures, 0 errors, 0 skipped** (103.13s) | **1. Passed** (live LLM + API + deterministic) |
| Disposable Backup Migration (`local_news_ai_pre_part03` `v4 -> v11`) | Isolated temp copy of pre-Part 03 DB | Upgraded `v4 -> [1..11]`, `integrity=ok`, `2` convs / `26` msgs / `14` facts preserved | **1. Passed** (isolated copy) |
| SQLite FTS5 Cascade Trigger Test | Disposable temp DB | `FTS_BEFORE_DELETE=1`, `FTS_AFTER_CASCADE_DELETE=0` | **1. Passed** (isolated copy) |
| `cd frontend; npx tsc --noEmit; npm run build` | TypeScript compiler + Vite production bundler | Exit code `0`, `385.77 kB` JS bundle built in `5.47s` | **1. Passed** |
| Read-only Live API Inspection (`127.0.0.1:8000`) | `/api/diagnostics`, `/api/skills`, `/api/skills/companion/status`, `/api/agent/tools`, `/api/profile/pcm`, `/api/profile/learning/status` | HTTP `200 OK`, schema `v11`, `qwen3.5:4b` connected, `active_window` detected | **1. Passed** (live read-only) |
| Read-only Live UI Inspection via Headless Playwright (`127.0.0.1:5173`) | Initial shell, Settings dialog, all 10 `CognitiveProfileModal` tabs | `10` tabs rendered, `0` alert errors, `0` console errors, `0` HTTP `>=400` errors | **1. Passed** (read-only DOM) |
| Interactive Chrome DevTools MCP Audit | `chrome_devtools` MCP attachment | `DevToolsActivePort` not active on local Chrome | **7. Cannot verify** via DevTools MCP (mitigated via Playwright check) |

---

## 12. Consolidated Defect & Technical Debt Register

| ID | Severity | Phase | Component / File | Root Cause & Impact |
|---|---|---|---|---|
| **DEF-01** | **P1 (High)** | Part 10 | `dependencies.py` (`get_tool_registry` vs `get_skill_governance`), `agent/orchestrator.py` | **Conversational Agent / Skill Registry Disconnect:** `AgentOrchestrator` only receives the 6 legacy tools from `create_default_tool_registry()`. Qwen cannot call any of the 14 Part 10 workspace, dev, data, productivity, or companion skills during chat, and `ToolExecutor` lacks approval pause/resume flow. |
| **DEF-02** | **P1 (High)** | Part 10 / Security | `config.py` (`skills_workspace_root`), `skills/fs_tools.py`, `skills/governance.py` | **Over-permissive Workspace Write/Edit Scope:** `skills_workspace_root` defaults to `PROJECT_ROOT`, `fs_write_file` and `fs_edit_file` have `requires_approval=False`, and `_BLOCKED_SEGMENTS` fails to block `data/` (live SQLite DB) or `backend/app/` application code. Unapproved edits could corrupt code or user data. |
| **DEF-03** | **P2 (Medium)** | Part 10 / Security | `skills/governance.py` (`companion_launch_app`) | `companion_launch_app` launches desktop OS processes (`notepad`, `calc`, `explorer`, `vscode`) with `requires_approval=False` despite modifying OS desktop state. |
| **DEF-04** | **P2 (Medium)** | Part 10 / Packaging | `companion/service.py`, `skills/governance.py`, `backend/requirements.txt` | **Screenshot Dependency & False Availability:** `Pillow` (`PIL`) is missing in `.venv` and absent from `requirements.txt`, yet `/api/skills` reports `companion_screenshot.available = true`. |
| **DEF-05** | **P2 (Medium)** | Part 10 / Governance | `skills/governance.py` (`execute_skill`), `agent/tool_executor.py` | `SkillGovernanceEngine` uses `ToolExecutor`'s single global timeout (`25s`), ignoring per-skill `RegisteredTool.timeout_seconds` (`45s` for `dev_run_safe_command`, `10s` for FS) and ignoring `retry_policy`. |
| **DEF-06** | **P2 (Medium)** | Preview / Security | `frontend/src/components/WebCodePreview.tsx` | **Missing Preview Iframe CSP:** `buildPreviewSrcDoc()` omits a `<meta http-equiv="Content-Security-Policy">` tag (`default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'`), allowing AI-generated code in the iframe to attempt external network fetches or remote `<script>` loads. |
| **DEF-07** | **P2 (Medium)** | Part 03 / DB | `backend/app/db/migrations.py` (`_v5_provenance_and_historical_intelligence`) | `messages_fts` defines `AFTER INSERT` and `AFTER DELETE` triggers, but lacks an `AFTER UPDATE` trigger (`messages_fts_au`), risking stale FTS index text if any message content is later updated. |
| **DEF-08** | **P2 (Medium)** | Performance / AI | `backend/app/services/ollama_service.py` (`num_ctx=8192`) | Fixed `num_ctx=8192` allocates `5.0 GB` on `qwen3.5:4b`, exceeding the 4 GB RTX 3050 VRAM (`62% CPU / 38% GPU` split) and increasing generation latency. |
| **DEF-09** | **P3 (Low)** | Part 08 / Research | `backend/app/research/policy.py`, `agent/orchestrator.py` | `CURRENT_FACT_RE` matches generic tokens (`now`, `rate`, `score`), so Guard 1 can force `search_web` even after `get_current_datetime` already answered a local time query (`research_store.search_calls_used == 0`). |
| **DEF-10** | **P3 (Low)** | Parts 05 / 07 / 09 | `backend/app/agent/orchestrator.py` (lines 704–811) | Discovery and Twin fast-return chat branches exit before `learning_manager.enqueue_and_trigger(...)`, bypassing continuous-learning telemetry/insight extraction for those turns. |
| **DEF-11** | **P3 (Low)** | Security / Config | `backend/app/main.py`, `.env.example` | `companion_auth_token` is not registered in `configure_logging(..., extra_secrets=...)` and `COMPANION_*` / `SKILLS_WORKSPACE_ROOT` are undocumented in `.env.example`. |
| **DEF-12** | **P3 (Low)** | Frontend Quality | `frontend/src/main.tsx`, `frontend/src/components/CognitiveProfileModal.tsx` | Missing React `ErrorBoundary` around `<App />`, and `CognitiveProfileModal.tsx` has grown to 2,566 lines (119 KB) across 10 tabs. |
| **DEF-13** | **P4 (Info)** | API Naming / Ops | `backend/app/routers/health.py`, `companion/service.py` | `/api/diagnostics` uses the `"brave"` key even when `provider == "free_open_search"`; `WindowsLocalCompanion` exposes `port: 8765` metadata while running in-process without a standalone listener. |

---

## 13. Prioritised Remediation Roadmap

*Note: Per audit rules, none of these changes have been applied.*

- **Stage A — Critical Security & Data Safety (`DEF-02`, `DEF-03`, `DEF-06`, `DEF-11`):**
  1. Restrict `fs_write_file` / `fs_edit_file` sandbox boundaries in `fs_tools.py` (block `data/`, `*.db*`, `backend/`, `frontend/`, or move default `skills_workspace_root` to a dedicated `./workspace` folder), or enforce `requires_approval=True` for mutations outside user scratch folders.
  2. Require explicit user approval (`requires_approval=True`) for `companion_launch_app` and include `companion_auth_token` in `main.py` log redaction + `.env.example`.
  3. Inject strict CSP (`<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:;">`) into `WebCodePreview.tsx` `buildPreviewSrcDoc()`.
- **Stage B — Core Agent & Execution Integration (`DEF-01`, `DEF-05`, `DEF-04`, `DEF-07`):**
  1. Bridge `ToolExecutor` + `AgentOrchestrator` with `SkillGovernanceEngine` (expose low-risk skills to Qwen directly, surface interactive SSE `approval_required` frames in chat for moderate/high-risk skills, respect per-tool `timeout_seconds` & `retry_policy`).
  2. Add `Pillow` to `requirements.txt` (and check actual `importlib.util.find_spec("PIL")` for `companion_screenshot.available`).
  3. Add migration `v12` creating `messages_fts_au AFTER UPDATE ON messages`.
- **Stage C — Existing Feature Corrections (`DEF-09`, `DEF-10`, `DEF-13`):**
  1. Prevent Guard 1 in `orchestrator.py` from forcing web search when `get_current_datetime` already answered a local date/time query; enqueue background insight extraction on Twin/Discovery turns cleanly; clean `/api/diagnostics` `search` key naming.
- **Stage D — Future Computer-Control Readiness:**
  1. Break out `WindowsLocalCompanion` into an optional standalone local loopback HTTP/WebSocket daemon when OS UI Automation (`pywinauto`, keyboard/mouse input) is added, authenticated with an ephemeral token, and backed by an explicit vision/VLM model option alongside `qwen3.5:4b`.
- **Stage E — Performance & Frontend Maintainability (`DEF-08`, `DEF-12`):**
  1. Make `num_ctx` configurable (e.g., `4096` default on 4 GB VRAM systems, `8192` opt-in) to keep `qwen3.5:4b` 100% resident in RTX 3050 VRAM without 62% CPU spilling.
  2. Split `CognitiveProfileModal.tsx` into tab subcomponents (`tabs/OverviewTab.tsx`, `MemoryExplorerTab.tsx`, `CognitiveTwinTab.tsx`, `SkillsTab.tsx`, etc.) and wrap `<App />` in an `ErrorBoundary`.

---

## 14. Final Verdict & Answers to Key Audit Questions

**Overall Rating: B — Good foundation with corrections.**

1. **Does the application currently work as a usable Ruru AI assistant?** Yes. Chat, SSE streaming, Ruru/Srivan identity, persistent SQLite conversations, open research + Playwright browser fallback, Settings, PCI/PCM/Discovery/Twin APIs, Interactive Code Preview, and the 10-tab Cognitive Dashboard all run cleanly.
2. **Are Parts 01–06 actually functioning as reported?** Yes, verified across schema migrations, automated unit/integration tests, and live database inspection (`v11`, `Srivan` preserved, PCM at `v12`, seeded hypotheses isolated from validated items).
3. **Which previously reported features are only partially working?** In Part 03/05/09, live `data/local_news_ai.db` has zero user-run Discovery sessions, zero Decision Episodes, and zero historical `conversation_insights` yet; in **Part 10**, skills exist in REST/governance cleanly but are **not** connected to `AgentOrchestrator`'s `ToolRegistry`, and `companion_screenshot` fails cleanly at runtime because `Pillow` is not installed in `.venv`.
4. **Is `qwen3.5:4b` properly integrated?** Yes (`OLLAMA_MODEL=qwen3.5:4b`, `OLLAMA_ENABLE_THINKING=false`, explicit `qwen2.5:7b` fallback, tested live for identity recall, JSON, tool calling, and constructive disagreement), though `num_ctx=8192` forces 62% CPU offload on a 4 GB RTX 3050.
5. **Can the existing architecture support continuous cognitive learning?** Yes—already operational via `LearningManager` (`v9`), priority triage, paraphrase dedup, temporal aging, dirty PCM detection, and background recovery.
6. **Can the existing architecture support the Cognitive Twin?** Yes—`v10` schema, `CognitiveTwinEngine`, uncertainty disclosures, actual comparison, and calibration tracking are already in place and tested deterministically and via REST.
7. **Can the existing architecture support secure Windows computer control?** Structurally yes (`SkillGovernanceEngine` + approvals + audit logs + emergency stop + `WindowsLocalCompanion`), but **not safely yet** until `DEF-01` (Agent integration), `DEF-02` (`PROJECT_ROOT` write restriction / approval), `DEF-03` (`companion_launch_app` approval), and `DEF-04` (`Pillow`/UIA dependencies) are resolved.
8. **What must be fixed before further Parts / production computer control?** Address Stage A (`DEF-02`, `DEF-03`, `DEF-06`, `DEF-11`) and Stage B (`DEF-01`, `DEF-04`, `DEF-05`, `DEF-07`) first.
9. **Which components should never be rewritten because they are already working correctly?** `core/identity.py`, `db/database.py`, `db/migrations.py`, `db/repository.py`, `research/safety.py`, `research/browser_reader.py`, `personalization/bias_classifier.py`, `personalization/pcm_consolidator.py`, `personalization/learning_manager.py`, `services/ollama_service.py`, and `frontend/src/components/WebCodePreview.tsx` (only add CSP `<meta>`).
10. **Is a fundamental rewrite necessary? Why or why not?** **No.** Every subsystem cleanly composes inside a single FastAPI + SQLite WAL + React modular monolith. Targeted incremental fixes resolve every identified defect without risking data or working functionality.
