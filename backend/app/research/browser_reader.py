"""Managed read-only Playwright Chromium reader with strict SSRF and resource controls."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from app.core.errors import sanitize_error_message
from app.research.dates import extract_mentioned_dates
from app.research.safety import (
    UnsafeURLError,
    validate_content_type,
    validate_public_url,
)

logger = logging.getLogger(__name__)

BOT_BLOCK_MARKERS = (
    "verify you are human",
    "attention required! | cloudflare",
    "checking your browser before accessing",
    "please complete the security check",
    "captcha",
)


class BrowserReadError(Exception):
    """Raised when Playwright fails to load or extract a webpage."""


class BrowserUnavailableError(BrowserReadError):
    """Raised when Playwright browser rendering is disabled or failed to start."""


def _redirect_depth(request: Any) -> int:
    """Count redirect hops along Playwright's request.redirected_from chain."""
    depth = 0
    curr = getattr(request, "redirected_from", None)
    while curr is not None and depth < 20:
        depth += 1
        curr = getattr(curr, "redirected_from", None)
    return depth


def _clean_visible_text(text: str) -> str:
    """Collapse excessive blank lines from rendered DOM innerText."""
    lines = [line.strip() for line in text.splitlines()]
    cleaned: list[str] = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank:
                cleaned.append("")
            prev_blank = True
        else:
            cleaned.append(line)
            prev_blank = False
    return "\n".join(cleaned).strip()


class BrowserReader:
    """Manages a shared headless Chromium browser with isolated per-page contexts."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        navigation_timeout_ms: int = 20_000,
        max_content_chars: int = 12_000,
        max_redirects: int = 5,
        render_wait_ms: int = 1500,
        max_subresources: int = 60,
        route_fulfiller: Any | None = None,
    ) -> None:
        self.enabled = enabled
        self.navigation_timeout_ms = max(2000, navigation_timeout_ms)
        self.max_content_chars = max(500, max_content_chars)
        self.max_redirects = max(0, max_redirects)
        self.render_wait_ms = max(0, render_wait_ms)
        self.max_subresources = max(5, max_subresources)
        self._route_fulfiller = route_fulfiller

        self._lock = asyncio.Lock()
        self._playwright: Any = None
        self._browser: Any = None
        self._startup_error: str | None = None
        self._playwright_installed: bool = importlib.util.find_spec("playwright") is not None
        self._chromium_installed: bool | None = None
        self._proactor_loop: asyncio.AbstractEventLoop | None = None
        self._proactor_thread: threading.Thread | None = None
        self._proactor_init_lock = threading.Lock()
        self._worker_async_lock: asyncio.Lock | None = None

    def _needs_proactor_worker(self) -> bool:
        """Return True on Windows when caller runs inside SelectorEventLoop (e.g. uvicorn --reload)."""
        if sys.platform != "win32":
            return False
        try:
            loop = asyncio.get_running_loop()
            return isinstance(loop, asyncio.SelectorEventLoop)
        except RuntimeError:
            return False

    def _ensure_proactor_loop(self) -> asyncio.AbstractEventLoop:
        with self._proactor_init_lock:
            if self._proactor_loop is not None and self._proactor_loop.is_running():
                return self._proactor_loop
            ready = threading.Event()
            loop_holder: list[asyncio.AbstractEventLoop] = []

            def _worker() -> None:
                loop = asyncio.ProactorEventLoop()
                asyncio.set_event_loop(loop)
                self._worker_async_lock = asyncio.Lock()
                loop_holder.append(loop)
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    loop.close()

            t = threading.Thread(target=_worker, name="playwright-proactor", daemon=True)
            t.start()
            ready.wait(timeout=5.0)
            self._proactor_thread = t
            self._proactor_loop = loop_holder[0]
            return self._proactor_loop

    def _active_lock(self) -> asyncio.Lock:
        if self._proactor_loop is not None and self._worker_async_lock is not None:
            return self._worker_async_lock
        return self._lock

    async def _run_on_playwright_loop(self, coro_factory: Any) -> Any:
        """Run a coroutine on the Proactor worker thread when caller is on Windows SelectorEventLoop."""
        if not self._needs_proactor_worker():
            return await coro_factory(None)
        caller_loop = asyncio.get_running_loop()
        worker_loop = self._ensure_proactor_loop()
        fut = asyncio.run_coroutine_threadsafe(coro_factory(caller_loop), worker_loop)
        return await asyncio.wrap_future(fut)

    def _stop_proactor_loop(self) -> None:
        loop = self._proactor_loop
        thread = self._proactor_thread
        self._proactor_loop = None
        self._proactor_thread = None
        self._worker_async_lock = None
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    @property
    def playwright_installed(self) -> bool:
        """Return True if the playwright Python package is installed."""
        return self._playwright_installed

    @property
    def chromium_installed(self) -> bool:
        """Return True if the Playwright Chromium executable has been detected on disk."""
        if self.is_running:
            return True
        if self._chromium_installed is not None:
            return self._chromium_installed
        return False

    @property
    def is_running(self) -> bool:
        """Return True if a managed Chromium browser instance is currently connected."""
        return self._browser is not None and bool(getattr(self._browser, "is_connected", lambda: True)())

    async def probe_capabilities(self) -> None:
        """Inspect Playwright and Chromium availability safely without launching a window."""
        await self._run_on_playwright_loop(lambda _cl: self._probe_capabilities_impl())

    async def _probe_capabilities_impl(self) -> None:
        self._playwright_installed = importlib.util.find_spec("playwright") is not None
        if not self._playwright_installed:
            self._chromium_installed = False
            if self.enabled and not self._startup_error:
                self._startup_error = "Playwright package is not installed."
            return

        if self._playwright is not None:
            try:
                exec_path = Path(self._playwright.chromium.executable_path)
                browsers_root = exec_path.parent.parent.parent
                self._chromium_installed = exec_path.exists() or any(
                    browsers_root.glob("chromium_headless_shell-*/**/chrome-headless-shell*")
                )
            except Exception:
                self._chromium_installed = self.is_running
            return

        temp_pw = None
        try:
            from playwright.async_api import async_playwright

            temp_pw = await async_playwright().start()
            exec_path = Path(temp_pw.chromium.executable_path)
            browsers_root = exec_path.parent.parent.parent
            self._chromium_installed = exec_path.exists() or any(
                browsers_root.glob("chromium_headless_shell-*/**/chrome-headless-shell*")
            )
        except Exception as exc:
            self._chromium_installed = False
            if self.enabled and not self._startup_error:
                self._startup_error = sanitize_error_message(f"Playwright probe failed: {exc}")
        finally:
            if temp_pw is not None:
                try:
                    await temp_pw.stop()
                except Exception:
                    pass

    def get_status(self, user_fallback_enabled: bool | None = None) -> dict[str, Any]:
        """Return consistent, non-secret browser installation, config, and runtime state."""
        running = self.is_running
        chromium_ready = running or bool(self._chromium_installed)
        if not self._playwright_installed:
            status_code = "playwright_missing"
        elif not self.enabled:
            status_code = "disabled_by_backend"
        elif not chromium_ready:
            status_code = "chromium_missing"
        elif not running:
            status_code = "unavailable"
        elif user_fallback_enabled is False:
            status_code = "disabled_by_user"
        else:
            status_code = "operational"

        return {
            "playwright_installed": self._playwright_installed,
            "chromium_installed": chromium_ready,
            "browser_enabled": self.enabled,
            "user_fallback_enabled": user_fallback_enabled,
            "browser_available": running,
            "operational": status_code == "operational",
            "status": status_code,
            "error": sanitize_error_message(self._startup_error) if self._startup_error else None,
        }

    async def startup(self) -> None:
        """Probe capabilities and launch headless Chromium when enabled (never crashes caller)."""
        await self._run_on_playwright_loop(lambda _cl: self._startup_impl())

    async def _startup_impl(self) -> None:
        await self._probe_capabilities_impl()
        if not self.enabled:
            logger.info("Playwright browser disabled by BROWSER_ENABLED=false")
            return
        async with self._active_lock():
            await self._ensure_browser_locked(raise_on_error=False)
            if self.is_running:
                self._chromium_installed = True
                logger.info("Playwright headless Chromium initialized cleanly")

    async def shutdown(self) -> None:
        """Cleanly close the shared Chromium browser and Playwright driver."""
        if self._proactor_loop is not None and self._proactor_loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._shutdown_impl(), self._proactor_loop)
            await asyncio.wrap_future(fut)
            self._stop_proactor_loop()
            return
        await self._shutdown_impl()

    async def _shutdown_impl(self) -> None:
        async with self._active_lock():
            browser = self._browser
            pw = self._playwright
            self._browser = None
            self._playwright = None
            if browser is not None:
                try:
                    await browser.close()
                except Exception:
                    pass
            if pw is not None:
                try:
                    await pw.stop()
                except Exception:
                    pass

    async def _ensure_browser_locked(self, raise_on_error: bool = True) -> Any:
        if not self.enabled:
            raise BrowserUnavailableError("Browser rendering is disabled by configuration.")

        if self._browser is not None:
            is_conn = getattr(self._browser, "is_connected", None)
            if is_conn is None or is_conn():
                return self._browser
            self._browser = None

        try:
            from playwright.async_api import async_playwright

            if self._playwright is None:
                self._playwright = await async_playwright().start()

            self._browser = await self._playwright.chromium.launch(
                headless=True,
                args=[
                    "--disable-dev-shm-usage",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
            )
            self._chromium_installed = True
            self._startup_error = None
            return self._browser
        except Exception as exc:
            self._startup_error = sanitize_error_message(
                f"Playwright Chromium failed to launch: {exc}",
                fallback="Playwright Chromium failed to launch.",
            )
            logger.warning("%s", self._startup_error)
            await self._cleanup_failed_launch_locked()
            if raise_on_error:
                raise BrowserUnavailableError(self._startup_error) from exc
            return None

    async def _cleanup_failed_launch_locked(self) -> None:
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    async def _get_browser(self) -> Any:
        if not self.enabled:
            raise BrowserUnavailableError("Browser rendering is disabled by configuration.")
        async with self._active_lock():
            return await self._ensure_browser_locked(raise_on_error=True)

    async def fetch_and_extract(
        self,
        url: str,
        *,
        on_stage: Any | None = None,
    ) -> dict[str, Any]:
        """Render an approved public URL inside an isolated Chromium context and extract text."""

        async def _dispatch(caller_loop: asyncio.AbstractEventLoop | None) -> dict[str, Any]:
            if on_stage is not None and caller_loop is not None:
                async def _marshaled_stage(msg: str) -> None:
                    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(on_stage(msg), caller_loop))
                stage_cb = _marshaled_stage
            else:
                stage_cb = on_stage
            return await self._fetch_and_extract_impl(url, on_stage=stage_cb)

        return await self._run_on_playwright_loop(_dispatch)

    async def _fetch_and_extract_impl(
        self,
        url: str,
        *,
        on_stage: Any | None = None,
    ) -> dict[str, Any]:
        from app.research.webpage_reader import (
            WebpageReadError,
            _extract_with_trafilatura_and_bs4,
        )

        validated_url = await validate_public_url(url)
        browser = await self._get_browser()

        if on_stage is not None:
            await on_stage("Opening isolated browser context...")

        context = None
        page = None
        blocked_reason: str | None = None
        download_blocked = False
        subresource_count = 0

        try:
            context = await browser.new_context(
                accept_downloads=False,
                service_workers="block",
                java_script_enabled=True,
                ignore_https_errors=False,
                viewport={"width": 1280, "height": 800},
                user_agent="LocalNewsAI/0.5 (Playwright Read-Only Research)",
                locale="en-IN",
            )
            page = await context.new_page()
            page.set_default_navigation_timeout(self.navigation_timeout_ms)
            page.set_default_timeout(self.navigation_timeout_ms)

            def handle_download(download: Any) -> None:
                nonlocal download_blocked
                download_blocked = True
                try:
                    asyncio.create_task(download.cancel())
                except Exception:
                    pass

            page.on("download", handle_download)

            async def handle_route(route: Any, request: Any) -> None:
                nonlocal blocked_reason, subresource_count
                req_url = str(request.url or "")
                parsed = urlparse(req_url)
                scheme = parsed.scheme.lower()

                if scheme not in ("http", "https"):
                    if request.is_navigation_request() and blocked_reason is None:
                        blocked_reason = (
                            f"Blocked unsafe URL scheme '{scheme or 'unknown'}' in browser navigation."
                        )
                    await route.abort("accessdenied")
                    return

                if request.is_navigation_request():
                    depth = _redirect_depth(request)
                    if depth > self.max_redirects:
                        if blocked_reason is None:
                            blocked_reason = f"Exceeded maximum redirects ({self.max_redirects})."
                        await route.abort("failed")
                        return

                try:
                    await validate_public_url(req_url)
                except UnsafeURLError as exc:
                    if request.is_navigation_request() and blocked_reason is None:
                        blocked_reason = str(exc)
                    await route.abort("accessdenied")
                    return

                if not request.is_navigation_request():
                    subresource_count += 1
                    if subresource_count > self.max_subresources or request.resource_type in (
                        "media",
                        "font",
                    ):
                        await route.abort("blockedbyclient")
                        return

                if self._route_fulfiller is not None:
                    handled = await self._route_fulfiller(route, request)
                    if handled:
                        return

                await route.continue_()

            await context.route("**/*", handle_route)

            try:
                response = await page.goto(
                    validated_url,
                    wait_until="domcontentloaded",
                    timeout=self.navigation_timeout_ms,
                )
            except Exception as exc:
                if blocked_reason:
                    if "Blocked" in blocked_reason or "Unsupported" in blocked_reason:
                        raise UnsafeURLError(blocked_reason) from exc
                    raise BrowserReadError(blocked_reason) from exc
                if download_blocked:
                    raise BrowserReadError("File downloads are blocked by browser security policy.") from exc
                raise BrowserReadError(f"Browser navigation failed: {exc}") from exc

            if blocked_reason:
                if "Blocked" in blocked_reason or "Unsupported" in blocked_reason:
                    raise UnsafeURLError(blocked_reason)
                raise BrowserReadError(blocked_reason)

            if download_blocked:
                raise BrowserReadError("File downloads are blocked by browser security policy.")

            if response is None:
                raise BrowserReadError("Browser did not receive an HTTP response.")

            if response.status in (401, 403):
                raise BrowserReadError(
                    f"Webpage access denied or paywalled (HTTP {response.status})."
                )
            if response.status == 404:
                raise BrowserReadError("Webpage not found (HTTP 404).")
            if response.status == 429:
                raise BrowserReadError("Rate limited by target website (HTTP 429).")
            if response.status >= 400:
                raise BrowserReadError(f"Webpage returned HTTP {response.status}.")

            validate_content_type(response.headers.get("content-type"))

            final_url = await validate_public_url(page.url or validated_url)

            # Allow client-side JS frameworks to hydrate content briefly
            try:
                await page.wait_for_load_state(
                    "networkidle", timeout=min(4000, self.navigation_timeout_ms)
                )
            except Exception:
                pass
            if self.render_wait_ms > 0:
                await page.wait_for_timeout(self.render_wait_ms)

            rendered_html = await page.content()
            visible_text = await page.evaluate(
                "() => (document.body && document.body.innerText) ? document.body.innerText : ''"
            )

            extracted: dict[str, Any] | None = None
            try:
                extracted = await asyncio.to_thread(
                    _extract_with_trafilatura_and_bs4,
                    rendered_html,
                    final_url,
                    "text/html",
                    self.max_content_chars,
                )
            except WebpageReadError:
                extracted = None

            cleaned_visible = _clean_visible_text(str(visible_text or ""))
            if extracted is None or (
                len(str(extracted.get("content") or "")) < 150
                and len(cleaned_visible) > len(str((extracted or {}).get("content") or ""))
            ):
                if not cleaned_visible:
                    raise BrowserReadError(
                        "Browser rendered page but no readable article text was found."
                    )
                base_meta = extracted or {}
                truncated = len(cleaned_visible) > self.max_content_chars
                capped_content = cleaned_visible[: self.max_content_chars]
                page_title = (await page.title()).strip() or base_meta.get("title")
                extracted = {
                    "title": page_title,
                    "publisher": base_meta.get("publisher")
                    or (urlparse(final_url).hostname or "").lower().removeprefix("www.")
                    or None,
                    "canonical_url": base_meta.get("canonical_url") or final_url,
                    "published_at": base_meta.get("published_at"),
                    "updated_at": base_meta.get("updated_at"),
                    "mentioned_dates": extract_mentioned_dates(capped_content),
                    "author": base_meta.get("author"),
                    "content": capped_content,
                    "truncated": truncated,
                }

            body_text = str(extracted.get("content") or "").strip()
            lower_preview = body_text[:400].lower()
            if len(body_text) < 350 and any(marker in lower_preview for marker in BOT_BLOCK_MARKERS):
                raise BrowserReadError(
                    "Webpage blocked automated reading (CAPTCHA or anti-bot challenge detected)."
                )

            extracted["final_url"] = final_url
            extracted["fetch_method"] = "playwright"
            extracted["browser_rendered"] = True
            extracted["extracted_characters"] = len(body_text)
            return extracted
        finally:
            if page is not None:
                try:
                    await page.close()
                except Exception:
                    pass
            if context is not None:
                try:
                    await context.close()
                except Exception:
                    pass
