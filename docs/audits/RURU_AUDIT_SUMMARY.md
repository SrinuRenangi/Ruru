# RURU — EXECUTIVE AUDIT SUMMARY

**Date:** 2026-12-19  
**Verdict:** **B — Good foundation with corrections** *(No rewrite required)*  
**Full Report:** [RURU_COMPLETE_12_PHASE_AUDIT.md](RURU_COMPLETE_12_PHASE_AUDIT.md)

---

## Key Snapshot
- **Codebase State:** Full Parts 01–12 codebase implemented on FastAPI + SQLAlchemy Async + SQLite WAL (`v11`, 24 tables + `messages_fts`) + React/TypeScript + Ollama (`qwen3.5:4b` primary, `qwen2.5:7b` explicit fallback).
- **Database Integrity:** Live `data/local_news_ai.db` (`970,752` bytes, `integrity=ok`, `WAL`, `FK=ON`, migrations `[1..11]`) verified intact. Earlier `2 convs / 26 msgs` vs `1 conv / 17 msgs` discrepancy explained cleanly via documented smoke-test deletion logs (`760c1f7a`, `f51f2ba0`); no corruption or silent reset occurred.
- **Verification Summary:**
  - Backend deterministic suite: **70 passed, 0 failed, 6 live skipped** (`unittest discover -s tests -v`).
  - Live Ollama suite (`RUN_LIVE_TESTS=1`): **6 passed, 0 failed** (`qwen3.5:4b`: identity `3.63s`, JSON `1.32s`, tool call `2.90s`; constructive disagreement verified live).
  - Pre-Part 03 backup migration check (`v4 -> v11` on disposable copy): **Passed (`integrity=ok`)**.
  - Frontend build & live DOM audit (`http://127.0.0.1:5173`): `tsc --noEmit` + `vite build` passed (`385.77 kB`); headless Playwright verified all **10 dashboard tabs** with **0 console errors** and **0 HTTP errors**.

## Top Actionable Findings
1. **DEF-01 (P1):** `AgentOrchestrator` (`get_tool_registry()`) only sees 6 research/system tools and cannot invoke the 14 Part 10 workspace/dev/data/productivity/companion skills managed by `SkillGovernanceEngine`.
2. **DEF-02 (P1):** `skills_workspace_root` defaults to `PROJECT_ROOT` while `fs_write_file`/`fs_edit_file` skip approval (`requires_approval=False`) and do not block `data/*.db` or `backend/app/`.
3. **DEF-03 / DEF-04 (P2):** `companion_launch_app` lacks `requires_approval=True`; `Pillow` (`PIL`) is missing in `.venv` despite `companion_screenshot` reporting `available: true`.
4. **DEF-06 / DEF-07 (P2):** `WebCodePreview.tsx` `srcDoc` lacks a strict `<meta http-equiv="Content-Security-Policy">` blocking remote fetches/scripts; `messages_fts` lacks an `AFTER UPDATE` trigger.
5. **DEF-08 / DEF-12 (P2–P3):** `num_ctx=8192` puts `qwen3.5:4b` at `5.0 GB` (`62% CPU / 38% GPU` split on the 4 GB RTX 3050); `CognitiveProfileModal.tsx` is a 2,566-line monolith without a top-level React `ErrorBoundary`.
