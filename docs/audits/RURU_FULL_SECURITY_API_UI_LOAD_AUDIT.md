# RURU — FULL-STACK SECURITY, API, UI, FUNCTIONAL, SMOKE, REGRESSION & LOAD AUDIT

**Audit Date:** 2026-12-19  
**Scope:** End-to-end verification across **Security, API, UI, Functionality, Smoke, Regression, and Load** using isolated disposable databases (`tempfile.TemporaryDirectory`) and read-only live checks (`127.0.0.1:8000` / `127.0.0.1:5173`) so persistent user data in `data/local_news_ai.db` remained untouched.

---

## 1. Executive Scorecard

| Suite | Outcome | Scope & Key Measurements |
|---|---|---|
| **Regression (`unittest discover`)** | **PASSED** (`71` run, `6` skipped live) | All 16 backend modules (`97.70s`), `0` failures, `0` errors (includes new `/go/v1/` relative-URL regression check). |
| **Smoke (Core Health & Status)** | **PASSED** (`9/9` HTTP 200) | `/api/health`, `/api/diagnostics`, `/api/ollama/status`, `/api/ollama/models`, `/api/search/status`, `/api/settings`, `/api/agent/tools`, `/api/skills`, `/api/skills/companion/status`. |
| **API & Functional Workflows** | **PASSED** | Conversations CRUD (`201/200/200/200/404`), Knowledge CRUD (`201/200/200`), Live `qwen3.5:4b` Discovery (`201/200/200`), PCM & Reasoning preview (`200/200/200`), Twin lifecycle (`201/201/200/200`), Skills approvals + Emergency Stop. |
| **Security & Penetration Probes** | **PASSED (with open P1–P2 items)** | Headers, CORS, SQLi, `extra="forbid"`, SSRF (`127.0.0.1`, `169.254.169.254`, `file:///`, `/go/v1/`), path traversal (`../../Windows/win.ini`, `.env`) blocked cleanly; open defects noted in Section 4. |
| **Load & SQLite Concurrency** | **PASSED (`0` errors)** | `25` req (`72.4 rps`, `p95=310.1ms`), `50` req (`137.5 rps`, `p95=342.7ms`), `100` req (`134.5 rps`, `p95=700.6ms`), `20` concurrent WAL writes (`33.2 rps`, `p95=489.7ms`, `0` locks). |
| **UI Build & Responsive Playwright** | **PASSED (`0` errors)** | `tsc --noEmit` + `vite build` (`4.43s`, `385.77 kB`); Desktop `1280x800` & Mobile `390x844` both show `0` horizontal overflows, `10/10` Cognitive Dashboard tabs error-free, `0` console/page/HTTP errors. |

---

## 2. Detailed Results by Category

### A. Regression & Live Research Verification
- **Command:** `cd backend; .\.venv\Scripts\python.exe -m unittest discover -s tests -v` (`RUN_LIVE_TESTS` unset)
- **Result:** `Ran 71 tests in 97.702s — OK (skipped=6)` (`0` failures, `0` errors).
- **Web Search URL Regression Verified (`FreeSearchProvider` + `ResearchStore`):**
  - Confirmed `test_rejects_relative_go_urls_in_search_store_and_free_search` (`tests.test_agent_research_browser`) passes alongside live search verification (`"find the worlds the top 3 best finance literature books till now. and list me them."` -> `5` valid `https://` URLs in `2.56s`, `3/3` HTTP full-text extractions succeeded).

### B. Smoke & Functional API Verification (Isolated Temp DB)
- **Smoke Endpoints (`9/9` HTTP 200):**
  - `GET /api/health` -> `200`
  - `GET /api/diagnostics` -> `200`
  - `GET /api/ollama/status` -> `200`
  - `GET /api/ollama/models` -> `200`
  - `GET /api/search/status` -> `200`
  - `GET /api/settings` -> `200`
  - `GET /api/agent/tools` -> `200`
  - `GET /api/skills` -> `200`
  - `GET /api/skills/companion/status` -> `200`
- **End-to-End Functional Flows:**
  - **Conversations CRUD:** `POST /api/conversations` (`201`) -> `GET` (`200`) -> `PATCH` (`200`) -> `DELETE` (`200`) -> post-delete `GET` (`404`).
  - **Personal Knowledge CRUD:** `POST /api/profile/knowledge` (`201`) -> `PATCH` (`200`) -> `DELETE` (`200`).
  - **Guided Cognitive Discovery (Live `qwen3.5:4b`):** `POST /api/profile/discovery/sessions` (`201`) -> `POST /answer` (`200`) -> `POST /control {"action": "complete"}` (`200`).
  - **PCM & Adaptive Reasoning:** `POST /api/profile/pcm/consolidate?force=true` (`200`) -> `GET /api/profile/pcm` (`200`) -> `GET /api/profile/reasoning/preview` (`200`).
  - **Cognitive Twin:** `POST /api/profile/twin/episodes` (`201`) -> `POST /api/profile/twin/simulate` (`201`) -> `POST /api/profile/twin/predictions/{id}/compare` (`200`) -> `GET /api/profile/twin/calibration` (`200`).
  - **Skills Governance:** Low-risk `data_analyze_table` (`success`), high-risk `external_send_message` gated (`approval_required`), `POST /api/skills/approvals/{id}/decision` (`approved`), re-execution (`success`, `sent_externally: false`), `emergency-stop` blocks `companion_launch_app` (`blocked`), `emergency-reset` restores (`emergency_stopped: false`).

### C. Security Audit Probes (Isolated Temp DB)
- **HTTP Hardening Headers:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`.
- **CORS Enforcement:** Preflight `Origin: https://evil.attacker.com` -> HTTP `400` (`Access-Control-Allow-Origin` omitted/`None`); `Origin: http://localhost:5173` -> HTTP `200` (`Access-Control-Allow-Origin: http://localhost:5173`).
- **Injection & Schema Validation:**
  - `GET /api/conversations/' OR 1=1--` -> HTTP `400` (strict UUID validation).
  - `GET /api/profile/history/search?q=' OR 1=1--; DROP TABLE messages;--` -> HTTP `200` (tokenized safely, zero SQL error or table drop).
  - `PATCH /api/settings {"unknown_hack_field": true}` -> HTTP `422` (`extra="forbid"`, zero Windows filesystem paths or stack traces leaked).
- **SSRF & Filesystem Sandbox:**
  - `WebpageReader.fetch_with_fallback()` rejected `http://127.0.0.1:8000/`, `http://169.254.169.254/latest/meta-data/`, `file:///C:/Windows/win.ini`, and `/go/v1/opaque` with `UnsafeURLError`.
  - `fs_read_file` rejected `../../Windows/win.ini` and `.env` with `status="error"`.

### D. Load & Concurrency Benchmark (ASGI `httpx.AsyncClient`, Temp DB, `BROWSER_ENABLED=false`)
- **Mixed Concurrent Reads (`/api/health`, `/api/conversations`, `/api/profile`, `/api/profile/pcm`, `/api/profile/history/search?q=trading`, `/api/skills`):**
  - **25 concurrent:** Wall `345.42 ms` | Throughput **`72.4 req/s`** | Errors **`0`** | Min `164.17 ms` | p50 `257.11 ms` | p95 `310.09 ms` | Max `311.02 ms`
  - **50 concurrent:** Wall `363.76 ms` | Throughput **`137.5 req/s`** | Errors **`0`** | Min `132.12 ms` | p50 `254.89 ms` | p95 `342.67 ms` | Max `354.70 ms`
  - **100 concurrent:** Wall `743.73 ms` | Throughput **`134.5 req/s`** | Errors **`0`** | Min `225.13 ms` | p50 `437.00 ms` | p95 `700.57 ms` | Max `724.29 ms`
- **Concurrent SQLite WAL Write Contention (`20` simultaneous `POST /api/profile/twin/episodes`):**
  - Wall `602.53 ms` | Throughput **`33.2 req/s`** | Errors **`0`** | p50 `155.97 ms` | p95 `489.69 ms` | Max `599.74 ms`

### E. UI TypeScript, Production Build & Responsive Playwright Audit
- **TypeScript + Bundle (`cd frontend; npx tsc --noEmit; npm run build`):** Passed cleanly (`4.43s`, `dist/assets/index-CfLgUYs6.js` `385.77 kB`).
- **Live Playwright Audit against `http://127.0.0.1:5173`:**
  - **Desktop (`1280x800`):** `overflow_main=false`, `overflow_modal=false`, Settings modal opened/closed cleanly, `10/10` Cognitive Dashboard tabs rendered with `0` alert errors, `0` console errors, `0` uncaught `pageerror`, `0` HTTP `>=400` responses.
  - **Mobile (`390x844`):** `overflow_main=false`, `overflow_modal=false`, Settings modal opened/closed cleanly, `10/10` Cognitive Dashboard tabs rendered cleanly, `0` console/page/HTTP errors.

---

## 3. Open Findings Summary (Carried Forward)
All verified probe suites passed; remaining design/security gaps identified during code inspection remain documented in [RURU_COMPLETE_12_PHASE_AUDIT.md](RURU_COMPLETE_12_PHASE_AUDIT.md):
1. **DEF-01 (P1):** Part 10 skills (`/api/skills`) are still isolated from `AgentOrchestrator` (`/api/agent/chat` exposes only 6 tools).
2. **DEF-02 (P1):** `skills_workspace_root` defaults to `PROJECT_ROOT` while `fs_write_file`/`fs_edit_file` have `requires_approval=False` and do not block `data/` or `backend/app/`.
3. **DEF-03 / DEF-04 (P2):** `companion_launch_app` lacks `requires_approval=True`; `Pillow` (`PIL`) is missing in `.venv` despite `companion_screenshot.available = true`.
4. **DEF-06 (P2):** `WebCodePreview.tsx` iframe lacks a `<meta http-equiv="Content-Security-Policy">` blocking remote fetches/CDN scripts.
5. **DEF-07 / DEF-08 (P2):** `messages_fts` lacks an `AFTER UPDATE` trigger; `num_ctx=8192` allocates `5.0 GB` (`62% CPU / 38% GPU` split on 4 GB RTX 3050 VRAM).
6. **DEF-12 (P3):** Missing React `ErrorBoundary` in `main.tsx` and `CognitiveProfileModal.tsx` (`2,566` lines) remains monolithic.
