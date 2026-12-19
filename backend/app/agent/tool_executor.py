"""Controlled, validated execution engine for registered agent tools."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from app.agent.agent_models import ToolCallRequest, ToolExecutionResult
from app.agent.tool_registry import ToolRegistry

if TYPE_CHECKING:
    from app.agent.execution_context import ExecutionContext


INTERNET_RESEARCH_TOOLS = {"search_news", "search_web", "read_webpage", "get_weather"}


class ToolExecutor:
    """Validates and executes only explicitly registered tools with safeguards."""

    def __init__(
        self,
        registry: ToolRegistry,
        tool_timeout_seconds: float = 10.0,
        max_output_chars: int = 8000,
    ) -> None:
        self.registry = registry
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_output_chars = max_output_chars

    @staticmethod
    def _parse_raw_arguments(raw_arguments: Any) -> dict[str, Any]:
        """Normalize raw model tool arguments into a dictionary or raise ValueError."""
        if raw_arguments is None:
            return {}
        if isinstance(raw_arguments, dict):
            return raw_arguments
        if isinstance(raw_arguments, str):
            stripped = raw_arguments.strip()
            if not stripped:
                return {}
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Arguments string is not valid JSON: {exc.msg}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("Tool arguments JSON must decode to an object.")
            return parsed
        raise ValueError(
            f"Unsupported tool arguments type '{type(raw_arguments).__name__}'; expected JSON object."
        )

    @staticmethod
    def _format_validation_error(exc: ValidationError) -> str:
        """Convert Pydantic validation errors into a concise readable string."""
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(segment) for segment in err.get("loc", [])) or "arguments"
            msg = err.get("msg", "invalid value")
            parts.append(f"{loc}: {msg}")
        return "; ".join(parts)

    def _validate_and_cap_output(self, raw_output: Any) -> tuple[Any, bool]:
        """Ensure tool output is JSON-serializable and within max_output_chars."""
        if raw_output is None:
            raise ValueError("Tool returned None instead of a structured result.")

        try:
            serialized = json.dumps(raw_output, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Tool output is not JSON-serializable: {exc}") from exc

        if len(serialized) <= self.max_output_chars:
            return raw_output, False

        preview_limit = max(200, self.max_output_chars - 120)
        return (
            {
                "truncated_preview": serialized[:preview_limit],
                "original_length": len(serialized),
                "note": f"Output exceeded {self.max_output_chars} characters and was truncated.",
            },
            True,
        )

    async def execute(
        self,
        request: ToolCallRequest,
        context: ExecutionContext | None = None,
    ) -> ToolExecutionResult:
        """Validate arguments, invoke the registered tool with timeout, and validate output."""
        start = time.monotonic()
        tool_name = (request.name or "").strip()

        def elapsed_ms() -> int:
            return int((time.monotonic() - start) * 1000)

        if not tool_name:
            return ToolExecutionResult(
                call_id=request.call_id,
                tool_name="<missing>",
                success=False,
                error="Malformed tool call: missing tool name.",
                duration_ms=elapsed_ms(),
            )

        if (
            context is not None
            and getattr(context, "research_settings", None) is not None
            and context.research_settings.research_mode == "local_only"
            and tool_name in INTERNET_RESEARCH_TOOLS
        ):
            return ToolExecutionResult(
                call_id=request.call_id,
                tool_name=tool_name,
                success=False,
                error=(
                    f"Tool '{tool_name}' is disabled because the active research mode is Local Only."
                ),
                duration_ms=elapsed_ms(),
            )

        tool = self.registry.get(tool_name)
        if tool is None:
            allowed = ", ".join(self.registry.list_names())
            return ToolExecutionResult(
                call_id=request.call_id,
                tool_name=tool_name,
                success=False,
                error=f"Unknown or unapproved tool '{tool_name}'. Allowed tools: {allowed}.",
                duration_ms=elapsed_ms(),
            )

        try:
            parsed_args = self._parse_raw_arguments(request.raw_arguments)
        except ValueError as exc:
            return ToolExecutionResult(
                call_id=request.call_id,
                tool_name=tool_name,
                success=False,
                error=f"Malformed tool arguments for '{tool_name}': {exc}",
                duration_ms=elapsed_ms(),
            )

        try:
            validated_args = tool.args_schema.model_validate(parsed_args)
        except ValidationError as exc:
            return ToolExecutionResult(
                call_id=request.call_id,
                tool_name=tool_name,
                success=False,
                error=(
                    f"Invalid arguments for '{tool_name}': "
                    f"{self._format_validation_error(exc)}"
                ),
                duration_ms=elapsed_ms(),
            )

        try:
            if tool.requires_context:
                if context is None:
                    raise RuntimeError(
                        f"Tool '{tool_name}' requires an active ExecutionContext."
                    )
                if inspect.iscoroutinefunction(tool.handler):
                    coro = tool.handler(validated_args, context)
                else:
                    coro = asyncio.to_thread(tool.handler, validated_args, context)
            else:
                if inspect.iscoroutinefunction(tool.handler):
                    coro = tool.handler(validated_args)
                else:
                    coro = asyncio.to_thread(tool.handler, validated_args)
            raw_output = await asyncio.wait_for(coro, timeout=self.tool_timeout_seconds)
        except asyncio.TimeoutError:
            return ToolExecutionResult(
                call_id=request.call_id,
                tool_name=tool_name,
                success=False,
                error=(
                    f"Tool '{tool_name}' timed out after "
                    f"{self.tool_timeout_seconds:.1f}s."
                ),
                duration_ms=elapsed_ms(),
            )
        except Exception as exc:
            return ToolExecutionResult(
                call_id=request.call_id,
                tool_name=tool_name,
                success=False,
                error=str(exc) or f"Tool '{tool_name}' failed during execution.",
                duration_ms=elapsed_ms(),
            )

        try:
            validated_output, truncated = self._validate_and_cap_output(raw_output)
        except ValueError as exc:
            return ToolExecutionResult(
                call_id=request.call_id,
                tool_name=tool_name,
                success=False,
                error=f"Invalid tool output from '{tool_name}': {exc}",
                duration_ms=elapsed_ms(),
            )

        return ToolExecutionResult(
            call_id=request.call_id,
            tool_name=tool_name,
            success=True,
            output=validated_output,
            truncated=truncated,
            duration_ms=elapsed_ms(),
        )
