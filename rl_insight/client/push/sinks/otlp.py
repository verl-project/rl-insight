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

"""Built-in sink that exports spans to an external OTLP/HTTP collector.

It subscribes to the ``trace`` stream and keeps the full span structure
(name, caller-supplied start/end time, attributes) instead of collapsing it to
a duration, so an external Tempo/Jaeger backend renders the same timeline as
the managed Ray backend. Metric events are no-ops here: pair this sink with a
metrics sink (logging, remote-write, ...) when both signals are needed.

OpenTelemetry is imported at module load time. The push driver loader
(:func:`rl_insight.client.push.driver.build_sink`) treats the resulting
ImportError as "sink unavailable", so installs without the ``otel`` extra keep
working as long as this sink is not configured.
"""

from __future__ import annotations

import os
from typing import Any, Mapping
from urllib.parse import urlparse

from omegaconf import OmegaConf

from .base import PushSink

# OTLP attribute values: scalars or homogeneous sequences of scalars.
_SCALAR = (str, bool, int, float)
_DEFAULT_SERVICE_NAME = "rl_insight_monitor"
_DEFAULT_STRIP_PREFIX = "trace."
_JD_TRACE_LABELS = {
    "job-name": "PROJECT_NAME",
    "namespace": "EA_GROUP",
    "pod": "HOSTNAME",
}


def _clean_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only OpenTelemetry-compatible attribute values."""
    out: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        if isinstance(value, bool) or isinstance(value, (str, int, float)):
            out[str(key)] = value
        elif (
            isinstance(value, (list, tuple))
            and value
            and all(isinstance(item, _SCALAR) for item in value)
        ):
            out[str(key)] = list(value)
    return out


def _endpoint(value: Any) -> str:
    raw = str(value or "").strip()
    parsed = urlparse(raw)
    try:
        valid_port = parsed.port is None or 1 <= parsed.port <= 65535
    except ValueError:
        valid_port = False
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.fragment
        or any(c.isspace() for c in raw)
        or not valid_port
    ):
        raise ValueError("OTLP endpoint requires a valid HTTP(S) URL")
    return raw.rstrip("/")


def _headers(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("OTLP headers must be a mapping")
    return {
        str(key): str(item)
        for key, item in value.items()
        if isinstance(item, (str, int, float, bool))
        and not any(c in str(key) + str(item) for c in "\r\n")
    }


def _platform_attributes(platform: str) -> dict[str, str]:
    """Return required tags frozen from this process's environment."""
    if platform.strip().lower() != "jd":
        return {}
    missing = [
        env_name for env_name in _JD_TRACE_LABELS.values() if not os.environ.get(env_name)
    ]
    if missing:
        raise ValueError(
            "platform 'jd' requires environment variables: " + ", ".join(missing)
        )
    return {
        key: str(os.environ[env_name])
        for key, env_name in _JD_TRACE_LABELS.items()
    }


class OtlpSpanSink(PushSink):
    """Export completed spans through an OTLP/HTTP ``OTLPSpanExporter``."""

    def __init__(
        self,
        endpoint: str,
        *,
        service_name: str = _DEFAULT_SERVICE_NAME,
        strip_name_prefix: str = _DEFAULT_STRIP_PREFIX,
        headers: Mapping[str, str] | None = None,
        exporter: Any | None = None,
        platform: str = "",
    ) -> None:
        super().__init__("")
        # A missing otel install raises ImportError at module load; the push
        # driver loader catches it and disables only this sink.
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        self._strip = strip_name_prefix
        self._platform_attributes = _platform_attributes(platform)
        self._exporter = exporter or OTLPSpanExporter(
            endpoint=endpoint, headers=dict(headers or {}) or None
        )
        self._provider = TracerProvider(
            resource=Resource.create({"service.name": service_name})
        )
        self._provider.add_span_processor(BatchSpanProcessor(self._exporter))
        self._tracer = self._provider.get_tracer("rl-insight-push")

    # Metrics are not exported by this sink; subscribe it to the trace stream.
    def emit_counter(self, name: str, value: float, tags: Mapping[str, str]) -> None:
        return None

    def emit_store(self, name: str, value: float, tags: Mapping[str, str]) -> None:
        return None

    def emit_timer(self, name: str, value_us: float, tags: Mapping[str, str]) -> None:
        return None

    def emit_span(
        self,
        name: str,
        start_time_ns: int,
        end_time_ns: int,
        attributes: Mapping[str, Any],
    ) -> None:
        span_name = name
        if self._strip and span_name.startswith(self._strip):
            span_name = span_name[len(self._strip) :]
        span = self._tracer.start_span(
            span_name,
            attributes={
                **self._platform_attributes,
                **_clean_attributes(attributes),
            },
            start_time=int(start_time_ns),
        )
        span.end(end_time=int(end_time_ns))

    def flush(self) -> None:
        self._provider.force_flush()

    def close(self) -> None:
        self._provider.shutdown()


def create_sink(conf: Any) -> OtlpSpanSink:
    """Dotted-path factory; reads the OTLP endpoint from the sink config node."""
    endpoint = _endpoint(OmegaConf.select(conf, "endpoint"))
    service_name = str(OmegaConf.select(conf, "service_name") or _DEFAULT_SERVICE_NAME)
    strip_raw = OmegaConf.select(conf, "strip_name_prefix")
    strip_prefix = _DEFAULT_STRIP_PREFIX if strip_raw is None else str(strip_raw)
    headers = _headers(OmegaConf.select(conf, "headers"))
    platform = str(OmegaConf.select(conf, "platform") or "")
    return OtlpSpanSink(
        endpoint,
        service_name=service_name,
        strip_name_prefix=strip_prefix,
        headers=headers,
        platform=platform,
    )
