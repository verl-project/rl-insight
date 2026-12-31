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

"""Sink interface for the direct-emit (push) backend.

A sink receives metric names **relative to its own** :attr:`prefix`; the push
client supplies the stream segment (e.g. ``trainer.`` / ``trace.`` /
``rollout.``) and the sink prepends its deployment-specific root prefix.
Timers always use microseconds.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping

TagMap = Mapping[str, str]
AttrMap = Mapping[str, Any]

_NS_PER_US = 1000
_US_PER_SECOND = 1_000_000.0


class PushSink(ABC):
    """Abstract destination for direct metric emission.

    Args:
        prefix: Deployment-specific root prefix prepended to every metric.
    """

    def __init__(self, prefix: str = "") -> None:
        self._prefix = str(prefix or "").strip(".")

    @property
    def prefix(self) -> str:
        """Root metric prefix (no trailing dot)."""
        return self._prefix

    def metric_name(self, suffix: str) -> str:
        """Return the fully qualified metric name for a prefix-relative ``suffix``."""
        suffix = str(suffix).lstrip(".")
        return f"{self._prefix}.{suffix}" if self._prefix else suffix

    @abstractmethod
    def emit_counter(self, name: str, value: float, tags: TagMap) -> None:
        """Add ``value`` to a monotonic counter identified by ``name``."""

    @abstractmethod
    def emit_store(self, name: str, value: float, tags: TagMap) -> None:
        """Record the latest gauge ``value`` for ``name``."""

    @abstractmethod
    def emit_timer(self, name: str, value_us: float, tags: TagMap) -> None:
        """Record a duration ``value_us`` (microseconds) for ``name``."""

    def emit_histogram(self, name: str, value: float, tags: TagMap) -> None:
        """Record one histogram sample ``value`` for ``name``.

        Sinks that support native distributions (e.g. OTLP/Prometheus) override
        this; the default treats the observation as a timer value. Prometheus
        duration histograms following the ``*_seconds`` convention are converted
        from seconds to microseconds, while legacy unitless histograms (such as
        verl microsecond durations) are forwarded unchanged.
        """
        value_us = value * _US_PER_SECOND if name.endswith("_seconds") else value
        self.emit_timer(name, value_us, tags)

    def emit_span(
        self,
        name: str,
        start_time_ns: int,
        end_time_ns: int,
        attributes: AttrMap,
    ) -> None:
        """Record a completed span (``trace_span``/``trace_op``/``trace_state``).

        ``name`` is the stream-routed metric name and ``attributes`` carries the
        raw span attributes (including non-scalar values). Sinks with a tracing
        backend (e.g. OTLP/Tempo) override this to keep the span structure; the
        default collapses the span to its duration timer so metrics-only
        backends (such as a time-series store) need no tracing dependency.
        Agent-loop v2 spans (carrying ``agent.kind``) are skipped by this
        metrics-only fallback to prevent high-cardinality tag leaks.
        """
        if attributes and attributes.get("agent.kind") is not None:
            return
        duration_us = max(0, int(end_time_ns) - int(start_time_ns)) / _NS_PER_US
        tags = {
            str(key): str(value)
            for key, value in (attributes or {}).items()
            if value is not None and isinstance(value, (str, bool, int, float))
        }
        self.emit_timer(name, duration_us, tags)

    def emit_trace_span(
        self,
        name: str,
        start_time_ns: int,
        end_time_ns: int,
        attributes: AttrMap,
        *,
        span_context: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a completed span with optional distributed ``span_context``.

        Tracing sinks override this to preserve caller-supplied parent-child
        links. Custom sinks that only override :meth:`emit_span` keep receiving
        spans through that 4-argument hook, while metrics-only sinks inheriting
        the default timer fallback skip structured spans carrying
        ``span_context``.
        """
        uses_default_emit_span = (
            type(self).emit_span is PushSink.emit_span
            and "emit_span" not in self.__dict__
        )
        if span_context is not None and uses_default_emit_span:
            return
        self.emit_span(name, start_time_ns, end_time_ns, attributes)

    def flush(self) -> None:
        """Best-effort flush of any buffered points. Default: no-op."""

    def close(self) -> None:
        """Release resources. Default: flush then no-op."""
        self.flush()
