"""Deterministic tabular and structured data analysis skills."""

from __future__ import annotations

import csv
import io
import json
import statistics
from typing import Any, Literal

from pydantic import BaseModel, Field


class DataAnalyzeInput(BaseModel):
    data_format: Literal["csv", "json"] = "json"
    raw_data: str = Field(..., min_length=2, max_length=150_000)
    numeric_column: str | None = Field(default=None, max_length=80)
    group_by: str | None = Field(default=None, max_length=80)


def data_analyze_table(args: DataAnalyzeInput) -> dict[str, Any]:
    """Compute exact row counts, numeric summary statistics, and optional group totals."""
    rows: list[dict[str, Any]] = []
    if args.data_format == "csv":
        reader = csv.DictReader(io.StringIO(args.raw_data.strip()))
        rows = [dict(r) for r in reader if isinstance(r, dict)]
    else:
        parsed = json.loads(args.raw_data)
        if not isinstance(parsed, list):
            raise ValueError("JSON tabular input must be an array of objects.")
        rows = [dict(r) for r in parsed if isinstance(r, dict)]

    columns = sorted({str(k) for row in rows for k in row.keys()})
    numeric_stats: dict[str, float] | None = None
    grouped_counts: dict[str, int] = {}

    if args.numeric_column:
        vals: list[float] = []
        for row in rows:
            raw_v = row.get(args.numeric_column)
            if raw_v is None or raw_v == "":
                continue
            try:
                vals.append(float(raw_v))
            except (TypeError, ValueError):
                continue
        if vals:
            numeric_stats = {
                "count": len(vals),
                "sum": round(sum(vals), 4),
                "mean": round(statistics.mean(vals), 4),
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
            }

    if args.group_by:
        for row in rows:
            key = str(row.get(args.group_by, "<missing>"))
            grouped_counts[key] = grouped_counts.get(key, 0) + 1

    return {
        "row_count": len(rows),
        "columns": columns,
        "numeric_column": args.numeric_column,
        "numeric_stats": numeric_stats,
        "grouped_counts": grouped_counts or None,
    }
