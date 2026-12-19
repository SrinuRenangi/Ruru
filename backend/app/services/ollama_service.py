"""Dedicated service module for communicating with the local Ollama runtime."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx

from app.core.errors import sanitize_error_message
from app.core.identity import build_identity_system_block, ensure_unified_system_message
from app.schemas.chat import ChatMessage, ChatResponse

logger = logging.getLogger(__name__)
from app.schemas.ollama import (
    OllamaModelInfo,
    OllamaModelsResponse,
    OllamaStatusResponse,
)

_CHAT_FALLBACK_GUIDANCE = (
    "Provide clear, accurate, and helpful answers. In direct chat mode without web tools, "
    "do not invent live real-time facts you cannot verify; state limitations honestly."
)

DEFAULT_SYSTEM_PROMPT = f"{build_identity_system_block()}\n\n{_CHAT_FALLBACK_GUIDANCE}"


class OllamaServiceError(Exception):
    """Base exception for Ollama service errors."""


class OllamaConnectionError(OllamaServiceError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaModelNotFoundError(OllamaServiceError):
    """Raised when the requested model is not installed in Ollama."""


class OllamaGenerationError(OllamaServiceError):
    """Raised when Ollama fails while generating a response."""


def _matches_model(configured: str, installed_name: str) -> bool:
    """Return True if an installed Ollama model tag matches the configured name."""
    target = configured.strip()
    candidate = installed_name.strip()
    if target == candidate:
        return True
    if ":" not in target and candidate == f"{target}:latest":
        return True
    return False


def _prepare_messages(
    messages: list[ChatMessage],
    *,
    confirmed_user_name: str | None = None,
) -> list[dict[str, str]]:
    """Format conversation messages and ensure a single unified Ruru identity system prompt."""
    prepared = [{"role": msg.role, "content": msg.content} for msg in messages]
    return ensure_unified_system_message(
        prepared,
        confirmed_user_name=confirmed_user_name,
        extra_instructions=_CHAT_FALLBACK_GUIDANCE,
    )


def _supports_thinking_flag(model_name: str) -> bool:
    """Return True for model families that support Ollama's top-level 'think' toggle."""
    lowered = model_name.strip().lower()
    return lowered.startswith(("qwen3", "deepseek-r1", "qwq"))


class OllamaService:
    """Client wrapper around Ollama's official REST API."""

    def __init__(
        self,
        base_url: str,
        default_model: str,
        timeout: float = 120.0,
        *,
        fallback_model: str | None = "qwen2.5:7b",
        enable_thinking: bool = False,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.default_model = default_model.strip()
        self.timeout = timeout
        self.fallback_model = (fallback_model or "").strip() or None
        self.enable_thinking = bool(enable_thinking)

    def _apply_thinking(
        self, payload: dict[str, Any], target_model: str, think: bool | None
    ) -> None:
        effective = self.enable_thinking if think is None else bool(think)
        if _supports_thinking_flag(target_model):
            payload["think"] = effective
        elif think is not None:
            payload["think"] = bool(think)

    def resolve_model(self, model: str | None = None) -> str:
        """Return explicit model override or configured default model."""
        return model.strip() if model and model.strip() else self.default_model

    async def ping(self) -> bool:
        """Lightweight reachability check for background learning and diagnostics."""
        try:
            await self.list_models()
            return True
        except OllamaConnectionError:
            return False

    async def list_models(self) -> list[OllamaModelInfo]:
        """Fetch locally installed models from Ollama's GET /api/tags endpoint."""
        timeout = httpx.Timeout(10.0, connect=3.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                payload = response.json()
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Unable to connect to Ollama at {self.base_url}. Ensure the Ollama service is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaConnectionError(
                f"Timed out connecting to Ollama at {self.base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaConnectionError(
                f"Ollama returned HTTP {exc.response.status_code} when listing models."
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaConnectionError(
                f"Network error while contacting Ollama at {self.base_url}: {exc}"
            ) from exc
        except ValueError as exc:
            raise OllamaConnectionError(
                "Received invalid JSON response from Ollama /api/tags."
            ) from exc

        raw_models = payload.get("models", [])
        models: list[OllamaModelInfo] = []
        for item in raw_models:
            details = item.get("details") or {}
            name = item.get("name") or item.get("model") or ""
            if not name:
                continue
            models.append(
                OllamaModelInfo(
                    name=name,
                    model=item.get("model"),
                    size=item.get("size"),
                    digest=item.get("digest"),
                    modified_at=item.get("modified_at"),
                    parameter_size=details.get("parameter_size"),
                    quantization_level=details.get("quantization_level"),
                    family=details.get("family"),
                )
            )
        return models

    async def check_status(self, model: str | None = None) -> OllamaStatusResponse:
        """Return Ollama connectivity and configured model availability."""
        target_model = self.resolve_model(model)
        try:
            models = await self.list_models()
        except OllamaConnectionError as exc:
            return OllamaStatusResponse(
                connected=False,
                ollama_base_url=self.base_url,
                configured_model=target_model,
                model_available=False,
                available_models=[],
                error=str(exc),
            )

        available_names = [m.name for m in models]
        model_available = any(_matches_model(target_model, name) for name in available_names)
        fallback_available = bool(
            self.fallback_model
            and any(_matches_model(self.fallback_model, name) for name in available_names)
        )
        if model_available:
            error_msg = None
        else:
            fallback_hint = (
                f" Explicit fallback model '{self.fallback_model}' is installed if selected manually."
                if fallback_available
                else ""
            )
            error_msg = (
                f"Ollama is running, but model '{target_model}' was not found locally. "
                f"Run 'ollama pull {target_model}' to install it.{fallback_hint}"
            )
        return OllamaStatusResponse(
            connected=True,
            ollama_base_url=self.base_url,
            configured_model=target_model,
            model_available=model_available,
            fallback_model=self.fallback_model,
            fallback_available=fallback_available,
            available_models=available_names,
            error=error_msg,
        )

    async def get_models_status(self, model: str | None = None) -> OllamaModelsResponse:
        """Return detailed model metadata and availability for the configured model."""
        target_model = self.resolve_model(model)
        try:
            models = await self.list_models()
        except OllamaConnectionError as exc:
            return OllamaModelsResponse(
                connected=False,
                configured_model=target_model,
                model_available=False,
                models=[],
                error=str(exc),
            )

        model_available = any(_matches_model(target_model, item.name) for item in models)
        error_msg = (
            None
            if model_available
            else f"Configured model '{target_model}' is not installed in Ollama."
        )
        return OllamaModelsResponse(
            connected=True,
            configured_model=target_model,
            model_available=model_available,
            models=models,
            error=error_msg,
        )

    async def verify_model_available(self, model: str | None = None) -> str:
        """Verify Ollama is reachable and the target model is installed locally."""
        target_model = self.resolve_model(model)
        models = await self.list_models()
        if not any(_matches_model(target_model, item.name) for item in models):
            raise OllamaModelNotFoundError(
                f"Model '{target_model}' is not available in local Ollama. "
                f"Run 'ollama pull {target_model}' before chatting."
            )
        return target_model

    async def chat_once(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = 0.7,
        confirmed_user_name: str | None = None,
        think: bool | None = None,
    ) -> ChatResponse:
        """Send a non-streaming chat completion request to Ollama /api/chat."""
        target_model = await self.verify_model_available(model)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": _prepare_messages(messages, confirmed_user_name=confirmed_user_name),
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_ctx": 8192, "num_predict": 3072},
        }
        self._apply_thinking(payload, target_model, think)
        if temperature is not None:
            payload["options"]["temperature"] = temperature

        timeout = httpx.Timeout(self.timeout, connect=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Lost connection to Ollama at {self.base_url}."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaGenerationError(
                "Timed out waiting for a response from the local model."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = self._extract_error_detail(exc.response)
            if exc.response.status_code == 404:
                raise OllamaModelNotFoundError(detail) from exc
            raise OllamaGenerationError(detail) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise OllamaGenerationError(
                f"Failed to process response from Ollama: {exc}"
            ) from exc

        if data.get("error"):
            raise OllamaGenerationError(str(data["error"]))

        content = (data.get("message") or {}).get("content", "")
        if not content:
            raise OllamaGenerationError("Ollama returned an empty response.")

        return ChatResponse(
            model=data.get("model") or target_model,
            message=ChatMessage(role="assistant", content=content),
            done=bool(data.get("done", True)),
        )

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = 0.7,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        confirmed_user_name: str | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream chat completion events from Ollama's POST /api/chat endpoint."""
        target_model = self.resolve_model(model)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": _prepare_messages(messages, confirmed_user_name=confirmed_user_name),
            "stream": True,
            "keep_alive": "30m",
            "options": {"num_ctx": 8192, "num_predict": 3072},
        }
        self._apply_thinking(payload, target_model, think)
        if temperature is not None:
            payload["options"]["temperature"] = temperature

        timeout = httpx.Timeout(self.timeout, connect=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/api/chat", json=payload
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        detail = self._extract_error_detail(response)
                        yield {"type": "error", "error": detail}
                        return

                    saw_done = False
                    async for raw_line in response.aiter_lines():
                        if is_disconnected is not None and await is_disconnected():
                            return

                        line = raw_line.strip()
                        if not line:
                            continue

                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        if chunk.get("error"):
                            err_text = sanitize_error_message(str(chunk["error"]))
                            logger.warning("Ollama stream returned error: %s", err_text)
                            yield {"type": "error", "error": err_text}
                            return

                        content = (chunk.get("message") or {}).get("content") or ""
                        if content:
                            yield {"type": "token", "content": content}

                        if chunk.get("done"):
                            saw_done = True
                            yield {
                                "type": "done",
                                "model": chunk.get("model") or target_model,
                                "eval_count": chunk.get("eval_count"),
                                "total_duration": chunk.get("total_duration"),
                            }
                            return
                    if not saw_done:
                        logger.warning("Ollama stream closed unexpectedly before done=true")
                        yield {
                            "type": "error",
                            "error": "Ollama stream ended unexpectedly before response completion.",
                        }
        except httpx.ConnectError:
            logger.warning("Ollama unavailable at %s", self.base_url)
            yield {
                "type": "error",
                "error": f"Unable to connect to Ollama at {self.base_url}. Ensure Ollama is running.",
            }
        except httpx.TimeoutException:
            logger.warning("Ollama streaming request timed out")
            yield {
                "type": "error",
                "error": "Timed out while waiting for Ollama to generate a response.",
            }
        except httpx.RequestError as exc:
            logger.warning("Ollama request error: %s", type(exc).__name__)
            yield {
                "type": "error",
                "error": f"Communication error with Ollama ({type(exc).__name__}).",
            }

    async def chat_step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float | None = 0.2,
        timeout_override: float | None = None,
        think: bool | None = None,
    ) -> dict[str, Any]:
        """Run one non-streaming Ollama /api/chat step with optional native tool definitions."""
        target_model = self.resolve_model(model)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_ctx": 8192, "num_predict": 3072},
        }
        self._apply_thinking(payload, target_model, think)
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["options"]["temperature"] = temperature

        effective_timeout = (
            min(self.timeout, timeout_override)
            if timeout_override is not None
            else self.timeout
        )
        timeout = httpx.Timeout(max(1.0, effective_timeout), connect=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Unable to connect to Ollama at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaGenerationError(
                "Timed out waiting for a response from the local model."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = self._extract_error_detail(exc.response)
            if exc.response.status_code == 404:
                raise OllamaModelNotFoundError(detail) from exc
            raise OllamaGenerationError(detail) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise OllamaGenerationError(
                f"Failed to process response from Ollama: {exc}"
            ) from exc

        if data.get("error"):
            raise OllamaGenerationError(str(data["error"]))

        message = data.get("message")
        if not isinstance(message, dict):
            raise OllamaGenerationError("Ollama returned an invalid message payload.")

        return {
            "model": data.get("model") or target_model,
            "message": {
                "role": message.get("role") or "assistant",
                "content": message.get("content") or "",
                "tool_calls": message.get("tool_calls") or [],
            },
        }

    async def stream_chat_step(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float | None = 0.2,
        timeout_override: float | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream final agent synthesis tokens directly from Ollama /api/chat."""
        target_model = self.resolve_model(model)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",
            "options": {"num_ctx": 8192, "num_predict": 3072},
        }
        self._apply_thinking(payload, target_model, think)
        if temperature is not None:
            payload["options"]["temperature"] = temperature

        effective_timeout = (
            min(self.timeout, timeout_override)
            if timeout_override is not None
            else self.timeout
        )
        timeout = httpx.Timeout(max(1.0, effective_timeout), connect=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/api/chat", json=payload
                ) as response:
                    if response.status_code == 404:
                        await response.aread()
                        raise OllamaModelNotFoundError(self._extract_error_detail(response))
                    if response.status_code >= 400:
                        await response.aread()
                        raise OllamaGenerationError(self._extract_error_detail(response))

                    saw_done = False
                    async for raw_line in response.aiter_lines():
                        if is_disconnected is not None and await is_disconnected():
                            return
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            raise OllamaGenerationError(str(chunk["error"]))
                        content = (chunk.get("message") or {}).get("content") or ""
                        if content:
                            yield {"type": "token", "content": content}
                        if chunk.get("done"):
                            saw_done = True
                            yield {
                                "type": "done",
                                "model": chunk.get("model") or target_model,
                            }
                            return
                    if not saw_done:
                        raise OllamaGenerationError(
                            "Ollama stream closed unexpectedly before completion."
                        )
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Unable to connect to Ollama at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaGenerationError(
                "Timed out waiting for a response from the local model."
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaGenerationError(
                f"Failed to process stream from Ollama: {exc}"
            ) from exc

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        """Extract a human-readable error message from an Ollama error response."""
        try:
            data = response.json()
            if isinstance(data, dict) and data.get("error"):
                return str(data["error"])
        except ValueError:
            pass
        text = response.text.strip()
        if text:
            return text
        return f"Ollama request failed with HTTP {response.status_code}."
