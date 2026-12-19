"""Explicit registry of approved tools and Ollama function schema generation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.research.brave_search import BraveSearchProvider
from app.research.webpage_reader import WebpageReader
from app.tools.research_tools import (
    GetWeatherInput,
    ReadWebpageInput,
    SearchNewsInput,
    SearchWebInput,
    create_research_tool_handlers,
)
from app.tools.system_tools import (
    CalculateInput,
    GetCurrentDatetimeInput,
    calculate,
    get_current_datetime,
)

ToolHandler = Callable[..., Awaitable[dict[str, Any]] | dict[str, Any]]


def _clean_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a clean JSON Schema object suitable for Ollama tool definitions."""
    cleaned: dict[str, Any] = {
        "type": schema.get("type", "object"),
        "properties": {},
    }
    raw_props = schema.get("properties") or {}
    for prop_name, prop_def in raw_props.items():
        if isinstance(prop_def, dict):
            cleaned_prop = {
                k: v for k, v in prop_def.items() if k != "title"
            }
            cleaned["properties"][prop_name] = cleaned_prop

    if "required" in schema:
        cleaned["required"] = list(schema["required"])
    if "additionalProperties" in schema:
        cleaned["additionalProperties"] = schema["additionalProperties"]
    return cleaned


@dataclass(frozen=True)
class RegisteredTool:
    """Descriptor for an approved, callable Python tool / skill."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: ToolHandler
    requires_context: bool = False
    skill_id: str | None = None
    category: str = "system"
    risk_level: str = "low"
    required_permissions: tuple[str, ...] = ()
    requires_approval: bool = False
    timeout_seconds: float | None = None
    retry_policy: str = "none"
    available: bool = True

    def to_ollama_definition(self) -> dict[str, Any]:
        """Format this tool according to Ollama's /api/chat tools schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _clean_json_schema(self.args_schema.model_json_schema()),
            },
        }

    def to_skill_descriptor(self) -> dict[str, Any]:
        """Export full Skill Registry metadata for governance & dashboard observability."""
        return {
            "skill_id": self.skill_id or self.name,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "risk_level": self.risk_level,
            "required_permissions": list(self.required_permissions),
            "requires_approval": self.requires_approval,
            "timeout_seconds": self.timeout_seconds,
            "retry_policy": self.retry_policy,
            "available": self.available,
            "input_schema": _clean_json_schema(self.args_schema.model_json_schema()),
        }


class ToolRegistry:
    """Maintains an explicit allowlist of approved tools for the agent."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        """Register a tool by unique name."""
        if not tool.name or not tool.name.strip():
            raise ValueError("Tool name must be non-empty.")
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> RegisteredTool | None:
        """Return a registered tool by name, or None if not approved."""
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        """Return True if a tool name is explicitly registered."""
        return name in self._tools

    def list_names(self) -> list[str]:
        """Return the sorted list of registered tool names."""
        return sorted(self._tools.keys())

    def to_ollama_tools(self, exclude: set[str] | None = None) -> list[dict[str, Any]]:
        """Export registered tools in Ollama's function-calling schema, optionally filtering names."""
        blocked = exclude or set()
        return [
            tool.to_ollama_definition()
            for tool in self._tools.values()
            if tool.name not in blocked
        ]


def create_default_tool_registry(
    search_provider: BraveSearchProvider | None = None,
    webpage_reader: WebpageReader | None = None,
    browser_reader: Any | None = None,
) -> ToolRegistry:
    """Build the default tool registry with local tools and optional research tools."""
    registry = ToolRegistry()
    registry.register(
        RegisteredTool(
            name="get_current_datetime",
            description=(
                "Get the computer's current local date, time, day of the week, "
                "timezone name, and UTC offset. Takes no arguments."
            ),
            args_schema=GetCurrentDatetimeInput,
            handler=get_current_datetime,
            requires_context=True,
        )
    )
    registry.register(
        RegisteredTool(
            name="calculate",
            description=(
                "Perform a basic mathematical calculation (add, subtract, multiply, or divide) "
                "on two finite numbers a and b."
            ),
            args_schema=CalculateInput,
            handler=calculate,
        )
    )

    if search_provider is not None and webpage_reader is not None:
        handlers = create_research_tool_handlers(
            search_provider,
            webpage_reader,
            browser_reader=browser_reader,
        )
        registry.register(
            RegisteredTool(
                name="search_news",
                description=(
                    "Search the internet's dedicated news index for recent news articles. "
                    "Returns source_id, title, url, publisher, description, and available age/date metadata."
                ),
                args_schema=SearchNewsInput,
                handler=handlers["search_news"],
                requires_context=True,
            )
        )
        registry.register(
            RegisteredTool(
                name="search_web",
                description=(
                    "Search the wider web for official announcements, government/institutional reports, "
                    "background information, and primary sources. Returns source_id and metadata."
                ),
                args_schema=SearchWebInput,
                handler=handlers["search_web"],
                requires_context=True,
            )
        )
        registry.register(
            RegisteredTool(
                name="read_webpage",
                description=(
                    "Read and extract the full article text and metadata of a webpage using its "
                    "source_id returned by search_news or search_web."
                ),
                args_schema=ReadWebpageInput,
                handler=handlers["read_webpage"],
                requires_context=True,
            )
        )
        registry.register(
            RegisteredTool(
                name="get_weather",
                description=(
                    "Get live real-time weather conditions, temperature, feels-like, humidity, wind, "
                    "precipitation, and 3-day forecast for any neighborhood, city, or area."
                ),
                args_schema=GetWeatherInput,
                handler=handlers["get_weather"],
                requires_context=True,
            )
        )

    return registry
