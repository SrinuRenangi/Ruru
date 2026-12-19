"""Harmless local system tools for Part 2 agent verification."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import get_settings
from app.research.dates import get_local_time_context


class GetCurrentDatetimeInput(BaseModel):
    """Input schema for get_current_datetime (takes no arguments)."""

    model_config = ConfigDict(extra="forbid")


def get_current_datetime(
    _: GetCurrentDatetimeInput,
    context: Any | None = None,
) -> dict[str, Any]:
    """Return the current date, time, relative dates, and timezone offset."""
    tz_name = (
        context.research_settings.timezone
        if context is not None and getattr(context, "research_settings", None) is not None
        else get_settings().default_timezone
    )
    return get_local_time_context(tz_name)


class CalculateInput(BaseModel):
    """Validated input schema for basic mathematical calculations."""

    model_config = ConfigDict(extra="forbid")

    operation: Literal["add", "subtract", "multiply", "divide"] = Field(
        ...,
        description="Mathematical operation to perform: add, subtract, multiply, or divide.",
    )
    a: float = Field(..., description="First numeric operand.")
    b: float = Field(..., description="Second numeric operand.")

    @field_validator("a", "b", mode="before")
    @classmethod
    def reject_booleans(cls, value: Any) -> Any:
        """Reject boolean values so True/False are not coerced into 1.0/0.0."""
        if isinstance(value, bool):
            raise ValueError("Operand must be a number, not a boolean.")
        return value

    @field_validator("a", "b")
    @classmethod
    def validate_finite_number(cls, value: float) -> float:
        """Ensure operands are finite numbers (not NaN or Infinity)."""
        if not math.isfinite(value):
            raise ValueError("Operand must be a finite number.")
        return value


def _format_number(value: float) -> int | float:
    """Return an int when a floating result represents an exact integer."""
    if value.is_integer():
        return int(value)
    return round(value, 12)


def calculate(args: CalculateInput) -> dict[str, Any]:
    """Perform validated addition, subtraction, multiplication, or division."""
    if args.operation == "add":
        raw_result = args.a + args.b
        symbol = "+"
    elif args.operation == "subtract":
        raw_result = args.a - args.b
        symbol = "-"
    elif args.operation == "multiply":
        raw_result = args.a * args.b
        symbol = "*"
    elif args.operation == "divide":
        if args.b == 0:
            raise ValueError("Division by zero is not allowed.")
        raw_result = args.a / args.b
        symbol = "/"
    else:
        raise ValueError(f"Unsupported operation: {args.operation}")

    if not math.isfinite(raw_result):
        raise ValueError("Calculation produced a non-finite result.")

    formatted_result = _format_number(raw_result)
    return {
        "operation": args.operation,
        "a": _format_number(args.a),
        "b": _format_number(args.b),
        "result": formatted_result,
        "expression": f"{_format_number(args.a)} {symbol} {_format_number(args.b)} = {formatted_result}",
    }
