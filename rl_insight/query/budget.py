# Copyright (c) 2026 verl-project authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""UTF-8 byte-budget enforcement for JSON query responses."""

from __future__ import annotations

import json
from typing import Any

DEFAULT_MAX_RESPONSE_BYTES = 32 * 1024  # MCP response ceiling
_SECONDARY_LIST_KEYS = (
    "warnings",
    "series",
    "metrics",
    "traces",
    "spans",
    "experiments",
)


def encode_json_bytes(obj: Any) -> bytes:
    """Serialize *obj* to compact UTF-8 JSON bytes."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _mark_budget_truncated(payload: dict[str, Any]) -> None:
    payload["truncated"] = True
    reasons = payload.setdefault("truncation_reasons", [])
    if isinstance(reasons, list) and "response_bytes_budget" not in reasons:
        reasons.append("response_bytes_budget")


def _sync_returned_count(payload: dict[str, Any], list_key: str) -> None:
    items = payload.get(list_key)
    returned_key = f"returned_{list_key}"
    if isinstance(items, list) and returned_key in payload:
        payload[returned_key] = len(items)
        if list_key == "spans" and "span_offset" in payload:
            # Include the cursor in every size probe, even at digit boundaries.
            end = payload["span_offset"] + len(items)
            payload["partial"] = end < payload["total_spans"]
            payload["next_span_offset"] = end if payload["partial"] else None


def enforce_json_budget(
    payload: dict[str, Any],
    *,
    list_key: str | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Enforce a hard UTF-8 byte budget on a JSON response dict.

    None leaves the response unchanged. A positive budget guarantees
    ``len(encode_json_bytes(result)) <= max_bytes`` and valid JSON
    with ``truncated=True`` and ``"response_bytes_budget"`` in
    ``truncation_reasons`` whenever trimming occurs.
    """
    if max_bytes is None:
        return payload
    budget = max_bytes
    if type(budget) is not int or budget <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes!r}")
    if len(encode_json_bytes(payload)) <= budget:
        return payload

    _mark_budget_truncated(payload)

    # 1) Binary-search shrink the primary list field if present.
    if list_key and isinstance(payload.get(list_key), list):
        original = list(payload[list_key])
        lo, hi, best = 0, len(original), 0
        while lo <= hi:
            mid = (lo + hi) // 2
            payload[list_key] = original[:mid]
            _sync_returned_count(payload, list_key)
            if len(encode_json_bytes(payload)) <= budget:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        payload[list_key] = original[:best]
        _sync_returned_count(payload, list_key)
        if len(encode_json_bytes(payload)) <= budget:
            return payload

    # 2) Clear secondary list fields if still over budget.
    for key in _SECONDARY_LIST_KEYS:
        if key != list_key and isinstance(payload.get(key), list) and payload[key]:
            payload[key] = []
            _sync_returned_count(payload, key)
            if len(encode_json_bytes(payload)) <= budget:
                return payload

    # 3) Last resort: minimal valid envelope; reject if budget cannot fit it.
    minimal: dict[str, Any] = {
        "truncated": True,
        "truncation_reasons": ["response_bytes_budget"],
    }
    if list_key:
        minimal[list_key] = []
    min_size = len(encode_json_bytes(minimal))
    if min_size > budget:
        raise ValueError(
            f"max_response_bytes={budget} is too small for minimal valid JSON response "
            f"({min_size} bytes required)."
        )
    return minimal
