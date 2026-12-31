# Copyright (c) 2026 verl-project authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Schema constants, validation helpers, and content-filtering policy for Agent Loop Protocol v2."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

# Low-cardinality Prometheus metric names (RFC #254 Section 3.3).
METRIC_EPISODES_TOTAL = "agent_episodes_total"
METRIC_EPISODE_DURATION_SECONDS = "agent_episode_duration_seconds"
METRIC_OPERATIONS_TOTAL = "agent_operations_total"
METRIC_OPERATION_DURATION_SECONDS = "agent_operation_duration_seconds"
METRIC_TOKENS_TOTAL = "agent_tokens_total"
METRIC_GENERATION_REQUESTS_TOTAL = "agent_generation_requests_total"
METRIC_OUTPUTS_TOTAL = "agent_outputs_total"

# Long-duration histogram buckets in seconds covering ms to 30-minute episodes/sandboxes.
DEFAULT_DURATION_BUCKETS: tuple[float, ...] = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
    600.0,
    1200.0,
    1800.0,
)

PHASES: frozenset[str] = frozenset({"train", "eval", "standalone"})
EPISODE_STATUSES: frozenset[str] = frozenset(
    {"ok", "error", "timeout", "cancelled", "empty", "truncated", "aborted"}
)
OPERATION_STATUSES: frozenset[str] = frozenset(
    {"ok", "error", "timeout", "cancelled", "aborted", "skipped"}
)
SPAN_KINDS: frozenset[str] = frozenset(
    {"episode", "task", "generation", "sandbox", "tool", "scoring", "auxiliary"}
)
OPERATION_SPAN_KINDS: frozenset[str] = frozenset(
    {"task", "generation", "sandbox", "tool", "scoring", "auxiliary"}
)
METRIC_SPAN_KINDS: frozenset[str] = frozenset(
    {"task", "generation", "sandbox", "tool", "scoring"}
)
EXECUTION_MODES: frozenset[str] = frozenset({"initial", "continuation", "coalesced"})
PHYSICAL_EXECUTION_MODES: frozenset[str] = frozenset({"initial", "continuation"})
OUTPUT_DISPOSITIONS: frozenset[str] = frozenset({"retained", "dropped"})

CONTENT_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        "agent.content",
        "agent.prompt",
        "agent.response",
        "agent.completion",
        "agent.reasoning",
        "agent.messages",
        "agent.tool_args",
        "agent.tool_input",
        "agent.tool_output",
        "agent.stdout",
        "agent.stderr",
        "agent.command",
        "agent.patch",
        "agent.diff",
        "prompt",
        "response",
        "completion",
        "content",
        "reasoning",
        "messages",
        "tool_args",
        "tool_input",
        "tool_output",
        "stdout",
        "stderr",
        "llm.prompt",
        "llm.completion",
        "gen_ai.prompt",
        "gen_ai.completion",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.system_instructions",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
    }
)
CONTENT_ATTRIBUTE_PREFIXES: tuple[str, ...] = (
    "agent.content.",
    "llm.prompt.",
    "llm.completion.",
    "gen_ai.prompt.",
    "gen_ai.completion.",
    "gen_ai.input.",
    "gen_ai.output.",
)
ERROR_MESSAGE_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {"error.message", "error", "exception.message"}
)
RESERVED_PROTOCOL_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "agent.kind",
        "agent.episode_id",
        "agent.sample_id",
        "agent.attempt",
        "agent.step",
        "agent.trainer",
        "agent.runtime",
        "agent.phase",
        "agent.status",
        "agent.operation",
        "agent.operation.raw",
        "agent.task_reward",
        "agent.task_finished",
        "agent.final_reward",
        "agent.reward_source",
        "agent.outputs.retained",
        "agent.outputs.dropped",
        "agent.outputs.truncated",
        "agent.generation.execution_mode",
        "agent.generation.prompt_tokens",
        "agent.generation.completion_tokens",
        "agent.external_span_id",
        "agent.external_parent_span_id",
    }
)

_LABEL_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_.-]+")
_HIGH_CARDINALITY_OP_RE = re.compile(
    r"(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{16,})"
)
_WHITESPACE_RE = re.compile(r"\s+")
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)\b(bearer)\s+[a-z0-9._~+/=-]{6,}"),
        r"\1 [REDACTED]",
    ),
    (
        re.compile(
            r"(?i)(['\"]?)\b(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd)\b\1"
            r"\s*[:=]\s*(['\"])(?:\\.|(?!\3).)*\3"
        ),
        r"\1\2\1=\3[REDACTED]\3",
    ),
    (
        re.compile(
            r"(?i)(['\"]?)\b(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd)\b\1"
            r"\s*[:=]\s*[^\s,'\"};]+"
        ),
        r"\1\2\1=[REDACTED]",
    ),
    (
        re.compile(
            r"\b(sk-[a-zA-Z0-9_-]{8,}|gh[pousr]_[a-zA-Z0-9]{8,}|AKIA[0-9A-Z]{16})\b"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(r"(://)([^/\s:@]+):([^/\s@]+)(@)"),
        r"\1\2:[REDACTED]\4",
    ),
)


def validate_enum(value: str, *, allowed: frozenset[str], field_name: str) -> str:
    """Validate that ``value`` belongs to a closed low-cardinality vocabulary."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    normalized = value.strip()
    if normalized not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"Invalid {field_name} {value!r}; expected one of: {choices}")
    return normalized


def normalize_label(value: Any, *, default: str = "unknown", max_len: int = 64) -> str:
    """Normalize an open low-cardinality label (e.g. ``trainer``, ``runtime``, ``operation``).

    Adapters are responsible for keeping these labels low-cardinality (static
    identifiers rather than per-request IDs).
    """
    if value is None:
        return default
    raw = str(value).strip()
    if not raw:
        return default
    cleaned = _LABEL_SANITIZE_RE.sub("_", raw).strip("_")
    if not cleaned:
        return default
    return cleaned[:max_len]


def normalize_operation_label(value: Any) -> tuple[str, str | None]:
    """Normalize an ``operation`` Prometheus label, collapsing obvious ID-like values to ``other``.

    Returns ``(metric_label, raw_operation_if_collapsed)``.
    """
    label = normalize_label(value, default="unknown")
    if _HIGH_CARDINALITY_OP_RE.search(label):
        return "other", label
    return label, None


def is_content_attribute(key: str) -> bool:
    """Return True when ``key`` carries model/tool/sandbox payload content."""
    lowered = key.lower()
    if lowered in CONTENT_ATTRIBUTE_KEYS:
        return True
    return any(lowered.startswith(prefix) for prefix in CONTENT_ATTRIBUTE_PREFIXES)


def sanitize_error_message(message: Any, *, max_len: int = 256) -> str:
    """Sanitize and bound exception text independently of ``capture_content``."""
    text = _WHITESPACE_RE.sub(" ", str(message)).strip()
    if not text:
        return ""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    if len(text) > max_len:
        if max_len <= 3:
            return text[:max_len]
        return text[: max_len - 3] + "..."
    return text


def _is_otel_scalar(value: Any) -> bool:
    return isinstance(value, (str, bool, int, float))


def _coerce_attribute_value(
    value: Any, *, max_str_len: int
) -> str | bool | int | float | tuple[Any, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if len(value) > max_str_len:
            return (
                value[: max_str_len - 3] + "..."
                if max_str_len > 3
                else value[:max_str_len]
            )
        return value
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        items: list[Any] = []
        elem_type: type | None = None
        for item in value:
            if not _is_otel_scalar(item):
                return None
            item_type = type(item)
            if elem_type is None:
                elem_type = item_type
            elif item_type is not elem_type:
                return None
            if isinstance(item, str) and len(item) > max_str_len:
                items.append(
                    item[: max_str_len - 3] + "..."
                    if max_str_len > 3
                    else item[:max_str_len]
                )
            else:
                items.append(item)
        return tuple(items)
    return None


def filter_span_attributes(
    attributes: Mapping[str, Any] | None,
    *,
    capture_content: bool,
    max_attr_str_len: int = 4096,
    strip_reserved: bool = False,
) -> dict[str, Any]:
    """Filter span attributes for OTel safety, content capture, and secret redaction.

    Redacts known secret patterns in standard error attributes (``error.message``,
    ``error``, ``exception.message``) and drops known content keys/prefixes when
    ``capture_content`` is ``False``. Callers remain responsible for not placing
    sensitive payloads under arbitrary custom attribute keys.
    """
    if not attributes:
        return {}
    filtered: dict[str, Any] = {}
    for raw_key, raw_value in attributes.items():
        if raw_value is None:
            continue
        key = str(raw_key)
        if strip_reserved and key in RESERVED_PROTOCOL_ATTRIBUTES:
            continue
        if not capture_content and is_content_attribute(key):
            continue
        if key in ERROR_MESSAGE_ATTRIBUTE_KEYS:
            sanitized = sanitize_error_message(raw_value)
            if sanitized:
                filtered[key] = sanitized
            continue
        coerced = _coerce_attribute_value(raw_value, max_str_len=max_attr_str_len)
        if coerced is not None:
            filtered[key] = coerced
    return filtered
