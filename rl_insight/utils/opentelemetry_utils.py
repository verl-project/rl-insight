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

"""OpenTelemetry OTLP/HTTP trace export used by the monitor hub and push sinks."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_OFF,
    ALWAYS_ON,
    Sampler,
    SamplingResult,
)
from opentelemetry.trace import (
    NonRecordingSpan,
    SpanContext,
    TraceFlags,
    set_span_in_context,
)

logger = logging.getLogger(__name__)

__all__ = [
    "OpenTelemetryTraceCollector",
    "ScopedIdGenerator",
    "SpanContextSpec",
    "create_scoped_tracer_provider",
    "normalize_span_context",
    "record_otel_span",
]

_MAX_TRACE_ID = (1 << 128) - 1
_MAX_SPAN_ID = (1 << 64) - 1
_RANDOM_TRACE_ID_FLAG = int(getattr(TraceFlags, "RANDOM_TRACE_ID", 0x02))
_HEX_2_RE = re.compile(r"^[0-9a-fA-F]{2}$")
_HEX_16_RE = re.compile(r"^[0-9a-fA-F]{16}$")
_HEX_32_RE = re.compile(r"^[0-9a-fA-F]{32}$")

_OTEL_EXPORT_LOGGERS = (
    "opentelemetry.exporter.otlp.proto.http.trace_exporter",
    "opentelemetry.sdk.trace.export",
)


def _reduce_otel_export_log_noise() -> None:
    # Suppress WARNING retry spam; keep ERROR for real export failures.
    for name in _OTEL_EXPORT_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


def _parse_hex_or_int_id(
    value: Any, *, field_name: str, hex_len: int, max_value: int
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a {hex_len}-char hex string or int")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        raw = value.strip()
        pattern = _HEX_32_RE if hex_len == 32 else _HEX_16_RE
        if not pattern.fullmatch(raw):
            raise ValueError(f"{field_name} must be a valid {hex_len}-char hex string")
        parsed = int(raw, 16)
    else:
        raise ValueError(f"{field_name} must be a {hex_len}-char hex string or int")

    if parsed <= 0 or parsed > max_value:
        raise ValueError(f"{field_name} must be in range 1..{max_value:#x}")
    return parsed


def _parse_trace_flags(value: Any) -> int:
    if value is None:
        return int(TraceFlags.SAMPLED)
    if isinstance(value, bool):
        raise ValueError("trace_flags must be an integer 0..255 or 2-char hex string")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        raw = value.strip()
        if not _HEX_2_RE.fullmatch(raw):
            raise ValueError("trace_flags string must be 2 valid hex characters")
        parsed = int(raw, 16)
    else:
        raise ValueError("trace_flags must be an integer 0..255 or 2-char hex string")

    if parsed < 0 or parsed > 0xFF:
        raise ValueError("trace_flags must be between 0 and 255")
    return parsed


@dataclass(frozen=True)
class SpanContextSpec:
    """Validated distributed span identity attached to a ``TRACE`` event."""

    trace_id: int
    span_id: int
    parent_span_id: int | None = None
    trace_flags: int = int(TraceFlags.SAMPLED)
    is_remote: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.trace_id, bool) or not isinstance(self.trace_id, int):
            raise ValueError("trace_id must be an integer")
        if self.trace_id <= 0 or self.trace_id > _MAX_TRACE_ID:
            raise ValueError(f"trace_id must be in range 1..{_MAX_TRACE_ID:#x}")
        if isinstance(self.span_id, bool) or not isinstance(self.span_id, int):
            raise ValueError("span_id must be an integer")
        if self.span_id <= 0 or self.span_id > _MAX_SPAN_ID:
            raise ValueError(f"span_id must be in range 1..{_MAX_SPAN_ID:#x}")
        if self.parent_span_id is not None:
            if isinstance(self.parent_span_id, bool) or not isinstance(
                self.parent_span_id, int
            ):
                raise ValueError("parent_span_id must be an integer")
            if self.parent_span_id <= 0 or self.parent_span_id > _MAX_SPAN_ID:
                raise ValueError(
                    f"parent_span_id must be in range 1..{_MAX_SPAN_ID:#x}"
                )
            if self.parent_span_id == self.span_id:
                raise ValueError("parent_span_id must differ from span_id")
        if isinstance(self.trace_flags, bool) or not isinstance(self.trace_flags, int):
            raise ValueError("trace_flags must be an integer")
        if self.trace_flags < 0 or self.trace_flags > 0xFF:
            raise ValueError("trace_flags must be between 0 and 255")
        if not isinstance(self.is_remote, bool):
            raise ValueError("is_remote must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "trace_id": f"{self.trace_id:032x}",
            "span_id": f"{self.span_id:016x}",
            "trace_flags": int(self.trace_flags),
            "is_remote": self.is_remote,
        }
        if self.parent_span_id is not None:
            payload["parent_span_id"] = f"{self.parent_span_id:016x}"
        return payload


def normalize_span_context(
    span_context: Mapping[str, Any] | SpanContextSpec,
) -> SpanContextSpec:
    """Validate and normalize a caller-supplied ``span_context`` mapping."""
    if isinstance(span_context, SpanContextSpec):
        return span_context
    if not isinstance(span_context, Mapping):
        raise ValueError("span_context must be a mapping")

    trace_id = _parse_hex_or_int_id(
        span_context.get("trace_id"),
        field_name="trace_id",
        hex_len=32,
        max_value=_MAX_TRACE_ID,
    )
    span_id = _parse_hex_or_int_id(
        span_context.get("span_id"),
        field_name="span_id",
        hex_len=16,
        max_value=_MAX_SPAN_ID,
    )
    raw_parent = span_context.get("parent_span_id")
    parent_span_id: int | None
    if raw_parent is None or raw_parent == "":
        parent_span_id = None
    else:
        parent_span_id = _parse_hex_or_int_id(
            raw_parent,
            field_name="parent_span_id",
            hex_len=16,
            max_value=_MAX_SPAN_ID,
        )
        if parent_span_id == span_id:
            raise ValueError("parent_span_id must differ from span_id")

    trace_flags = _parse_trace_flags(span_context.get("trace_flags"))
    raw_remote = span_context.get("is_remote", True)
    if not isinstance(raw_remote, bool):
        raise ValueError("is_remote must be a boolean")

    return SpanContextSpec(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        trace_flags=trace_flags,
        is_remote=raw_remote,
    )


class ScopedIdGenerator(RandomIdGenerator):
    """Per-provider OpenTelemetry ``IdGenerator`` with scoped single-use overrides.

    Each exporter owns its own instance and ``ContextVar``s (never module-level),
    keeping concurrent tasks/threads isolated and avoiding Ray cloudpickle issues.
    ``_trace_id_random`` remains bound across the full ``start_span()`` call so
    ``is_trace_id_random()`` reports the exact randomness of the supplied trace ID
    even after ``generate_trace_id()`` has consumed the one-shot ID.
    """

    def __init__(self) -> None:
        super().__init__()
        suffix = str(id(self))
        self._trace_id: ContextVar[int | None] = ContextVar(
            f"rl_insight_otel_trace_id_{suffix}", default=None
        )
        self._span_id: ContextVar[int | None] = ContextVar(
            f"rl_insight_otel_span_id_{suffix}", default=None
        )
        self._trace_id_random: ContextVar[bool | None] = ContextVar(
            f"rl_insight_otel_trace_id_random_{suffix}", default=None
        )
        self._explicit_sampled: ContextVar[bool | None] = ContextVar(
            f"rl_insight_otel_explicit_sampled_{suffix}", default=None
        )

    @property
    def explicit_sampled(self) -> bool | None:
        return self._explicit_sampled.get()

    @contextmanager
    def override(
        self,
        *,
        trace_id: int | None,
        span_id: int | None,
        trace_id_random: bool | None,
        explicit_sampled: bool | None = None,
    ) -> Iterator[None]:
        trace_token = self._trace_id.set(trace_id)
        span_token = self._span_id.set(span_id)
        random_token = self._trace_id_random.set(trace_id_random)
        sampled_token = self._explicit_sampled.set(explicit_sampled)
        try:
            yield
        finally:
            self._trace_id.reset(trace_token)
            self._span_id.reset(span_token)
            self._trace_id_random.reset(random_token)
            self._explicit_sampled.reset(sampled_token)

    def generate_trace_id(self) -> int:
        override_id = self._trace_id.get()
        if override_id is not None:
            self._trace_id.set(None)
            return override_id
        return super().generate_trace_id()

    def generate_span_id(self) -> int:
        override_id = self._span_id.get()
        if override_id is not None:
            self._span_id.set(None)
            return override_id
        return super().generate_span_id()

    def is_trace_id_random(self) -> bool:
        override_random = self._trace_id_random.get()
        if override_random is not None:
            return override_random
        return True


class _ExplicitSpanContextSampler(Sampler):
    """Honor explicit distributed ``span_context`` sampling consistently across roots and children.

    Spans emitted without explicit ``span_context`` delegate verbatim to the
    provider's configured/env sampler, preserving existing ``OTEL_TRACES_SAMPLER``
    behavior while preventing ``parentbased_always_off`` from dropping explicit
    roots while keeping their children.
    """

    def __init__(self, delegate: Sampler, id_generator: ScopedIdGenerator) -> None:
        self._delegate = delegate
        self._id_generator = id_generator

    def should_sample(
        self,
        parent_context: Any,
        trace_id: int,
        name: str,
        kind: Any = None,
        attributes: Any = None,
        links: Any = None,
        trace_state: Any = None,
    ) -> SamplingResult:
        explicit_sampled = self._id_generator.explicit_sampled
        target: Sampler = (
            ALWAYS_ON
            if explicit_sampled is True
            else (ALWAYS_OFF if explicit_sampled is False else self._delegate)
        )
        return target.should_sample(
            parent_context,
            trace_id,
            name,
            kind=kind,
            attributes=attributes,
            links=links,
            trace_state=trace_state,
        )

    def get_description(self) -> str:
        return f"ExplicitSpanContextSampler({self._delegate.get_description()})"


def create_scoped_tracer_provider(
    *, resource: Resource, id_generator: ScopedIdGenerator
) -> TracerProvider:
    """Create a ``TracerProvider`` wired with scoped ID overrides and consistent explicit sampling."""
    provider = TracerProvider(resource=resource, id_generator=id_generator)
    provider.sampler = _ExplicitSpanContextSampler(provider.sampler, id_generator)
    return provider


def record_otel_span(
    tracer: Any,
    id_generator: ScopedIdGenerator,
    name: str,
    start_time_ns: int,
    end_time_ns: int,
    *,
    attributes: Mapping[str, Any] | None = None,
    span_context: Mapping[str, Any] | SpanContextSpec | None = None,
) -> None:
    """Record one completed span with optional explicit distributed ``span_context``."""
    if span_context is None:
        span = tracer.start_span(
            name,
            context=Context(),
            start_time=start_time_ns,
            attributes=attributes,
        )
        span.end(end_time=end_time_ns)
        return

    try:
        spec = normalize_span_context(span_context)
    except ValueError as exc:
        logger.warning(
            "[rl-insight] Ignoring invalid span_context for span %r (%s); "
            "exporting as standalone root span.",
            name,
            exc,
        )
        span = tracer.start_span(
            name,
            context=Context(),
            start_time=start_time_ns,
            attributes=attributes,
        )
        span.end(end_time=end_time_ns)
        return

    if not (spec.trace_flags & int(TraceFlags.SAMPLED)):
        return

    if spec.parent_span_id is not None:
        parent_ctx = set_span_in_context(
            NonRecordingSpan(
                SpanContext(
                    trace_id=spec.trace_id,
                    span_id=spec.parent_span_id,
                    is_remote=spec.is_remote,
                    trace_flags=TraceFlags(spec.trace_flags),
                )
            ),
            Context(),
        )
        override_trace_id: int | None = None
    else:
        parent_ctx = Context()
        override_trace_id = spec.trace_id

    trace_id_random = bool(spec.trace_flags & _RANDOM_TRACE_ID_FLAG)
    with id_generator.override(
        trace_id=override_trace_id,
        span_id=spec.span_id,
        trace_id_random=trace_id_random,
        explicit_sampled=True,
    ):
        span = tracer.start_span(
            name,
            context=parent_ctx,
            start_time=start_time_ns,
            attributes=attributes,
        )
    span.end(end_time=end_time_ns)


class OpenTelemetryTraceCollector:
    """Export closed spans to Tempo via OTLP/HTTP."""

    def __init__(self, namespace: str = "", endpoint: str | None = None) -> None:
        self._tracer = None
        self._provider: TracerProvider | None = None
        self._id_generator: ScopedIdGenerator | None = None
        if not endpoint:
            logger.warning(
                "[rl-insight] OpenTelemetry trace export is disabled because no OTLP endpoint "
                "was returned by the RL-Insight server."
            )
            return

        _reduce_otel_export_log_noise()
        self._id_generator = ScopedIdGenerator()
        provider = create_scoped_tracer_provider(
            resource=Resource.create({SERVICE_NAME: namespace}),
            id_generator=self._id_generator,
        )
        self._provider = provider
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
        )
        self._tracer = provider.get_tracer(__name__)

    @property
    def enabled(self) -> bool:
        return self._tracer is not None

    def flush(self) -> None:
        """Wait for queued spans without shutting down the shared provider."""
        if self._provider is not None and not self._provider.force_flush():
            raise TimeoutError("[rl-insight] Timed out flushing OpenTelemetry traces")

    def record_span(
        self,
        name: str,
        start_time_ns: int,
        end_time_ns: int,
        *,
        attributes: Mapping[str, Any] | None = None,
        span_context: Mapping[str, Any] | SpanContextSpec | None = None,
    ) -> None:
        if self._tracer is None or self._id_generator is None:
            return

        record_otel_span(
            self._tracer,
            self._id_generator,
            name,
            start_time_ns,
            end_time_ns,
            attributes=attributes,
            span_context=span_context,
        )
