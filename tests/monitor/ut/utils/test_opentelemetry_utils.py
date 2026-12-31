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

"""Unit tests for OpenTelemetry trace collection."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from opentelemetry.sdk.resources import SERVICE_NAME
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rl_insight.utils import opentelemetry_utils as otel_module


def test_init_should_disable_collection_when_endpoint_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = MagicMock()
    monkeypatch.setattr(otel_module, "OTLPSpanExporter", exporter)

    collector = otel_module.OpenTelemetryTraceCollector(
        namespace="trainer", endpoint=None
    )
    collector.record_span("ignored", 10, 20, attributes={"step": 1})
    collector.flush()

    assert collector.enabled is False
    exporter.assert_not_called()


def test_record_span_should_export_timing_attributes_and_resource_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(otel_module, "OTLPSpanExporter", lambda endpoint: exporter)
    monkeypatch.setattr(
        otel_module,
        "BatchSpanProcessor",
        lambda exporter: BatchSpanProcessor(exporter, schedule_delay_millis=60000),
    )
    collector = otel_module.OpenTelemetryTraceCollector(
        namespace="trainer-monitor", endpoint="http://tempo:4318/v1/traces"
    )

    collector.record_span(
        "rollout", 1_000_000, 2_500_000, attributes={"step": 7, "worker": "w0"}
    )

    assert exporter.get_finished_spans() == ()
    collector.flush()
    spans = exporter.get_finished_spans()
    assert collector.enabled is True
    assert len(spans) == 1
    assert spans[0].name == "rollout"
    assert (spans[0].start_time, spans[0].end_time) == (1_000_000, 2_500_000)
    assert spans[0].attributes == {"step": 7, "worker": "w0"}
    assert spans[0].resource.attributes[SERVICE_NAME] == "trainer-monitor"


def _make_collector(
    monkeypatch: pytest.MonkeyPatch, namespace: str = "trainer-monitor"
) -> tuple[otel_module.OpenTelemetryTraceCollector, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(otel_module, "OTLPSpanExporter", lambda endpoint: exporter)
    monkeypatch.setattr(
        otel_module,
        "BatchSpanProcessor",
        lambda exp: BatchSpanProcessor(exp, schedule_delay_millis=60000),
    )
    collector = otel_module.OpenTelemetryTraceCollector(
        namespace=namespace, endpoint="http://tempo:4318/v1/traces"
    )
    return collector, exporter


def test_record_span_should_preserve_parent_child_links_and_trace_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collector, exporter = _make_collector(monkeypatch)
    trace_id_hex = "0123456789abcdef0123456789abcdef"
    root_span_hex = "1111111111111111"
    task_span_hex = "2222222222222222"
    gen_span_hex = "3333333333333333"

    # Emit children out of order before root closes.
    collector.record_span(
        "agent_generation",
        200,
        300,
        attributes={"agent.kind": "generation"},
        span_context={
            "trace_id": trace_id_hex,
            "span_id": gen_span_hex,
            "parent_span_id": task_span_hex,
            "trace_flags": 1,
        },
    )
    collector.record_span(
        "agent_task",
        150,
        350,
        attributes={"agent.kind": "task"},
        span_context={
            "trace_id": trace_id_hex,
            "span_id": task_span_hex,
            "parent_span_id": root_span_hex,
            "trace_flags": 1,
        },
    )
    collector.record_span(
        "agent_episode",
        100,
        400,
        attributes={"agent.kind": "episode"},
        span_context={
            "trace_id": trace_id_hex,
            "span_id": root_span_hex,
            "trace_flags": 1,
        },
    )
    # Follow up with a legacy random root span to verify single-use consumption.
    collector.record_span("legacy_root", 500, 600, attributes={"step": 1})

    collector.flush()
    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert len(by_name) == 4

    root = by_name["agent_episode"]
    task = by_name["agent_task"]
    gen = by_name["agent_generation"]
    legacy = by_name["legacy_root"]

    assert f"{root.context.trace_id:032x}" == trace_id_hex
    assert f"{root.context.span_id:016x}" == root_span_hex
    assert root.parent is None
    assert int(root.context.trace_flags) == 1

    assert f"{task.context.trace_id:032x}" == trace_id_hex
    assert f"{task.context.span_id:016x}" == task_span_hex
    assert task.parent is not None
    assert f"{task.parent.span_id:016x}" == root_span_hex

    assert f"{gen.context.trace_id:032x}" == trace_id_hex
    assert f"{gen.context.span_id:016x}" == gen_span_hex
    assert gen.parent is not None
    assert f"{gen.parent.span_id:016x}" == task_span_hex

    assert legacy.context.trace_id != root.context.trace_id
    assert legacy.context.span_id != root.context.span_id
    assert legacy.parent is None


def test_record_span_should_ignore_ambient_span_and_honor_unsampled_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collector, exporter = _make_collector(monkeypatch)
    assert collector._tracer is not None

    with collector._tracer.start_as_current_span("ambient_active"):
        collector.record_span("legacy_root", 10, 20, attributes={})
        collector.record_span(
            "explicit_root",
            30,
            40,
            attributes={},
            span_context={
                "trace_id": "abcdef0123456789abcdef0123456789",
                "span_id": "aaaaaaaaaaaaaaaa",
                "trace_flags": 3,
            },
        )
        collector.record_span(
            "unsampled_root",
            50,
            60,
            attributes={},
            span_context={
                "trace_id": "fedcba9876543210fedcba9876543210",
                "span_id": "bbbbbbbbbbbbbbbb",
                "trace_flags": 0,
            },
        )
        collector.record_span(
            "unsampled_child",
            55,
            58,
            attributes={},
            span_context={
                "trace_id": "fedcba9876543210fedcba9876543210",
                "span_id": "cccccccccccccccc",
                "parent_span_id": "bbbbbbbbbbbbbbbb",
                "trace_flags": 0,
            },
        )

    collector.flush()
    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert set(by_name) == {"ambient_active", "legacy_root", "explicit_root"}
    assert by_name["legacy_root"].parent is None
    assert by_name["explicit_root"].parent is None
    assert int(by_name["explicit_root"].context.trace_flags) & 1 == 1
    if hasattr(otel_module.TraceFlags, "RANDOM_TRACE_ID"):
        assert (
            int(by_name["explicit_root"].context.trace_flags)
            & int(otel_module.TraceFlags.RANDOM_TRACE_ID)
        ) != 0


def test_normalize_span_context_rejects_invalid_and_collector_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    for invalid in (
        {"trace_id": "0" * 32, "span_id": "1" * 16},
        {"trace_id": "1" * 32, "span_id": "0" * 16},
        {"trace_id": "not-hex", "span_id": "1" * 16},
        {"trace_id": "1" * 32, "span_id": "0x00000000000001"},
        {"trace_id": "1" * 32, "span_id": "+1234567890abcde"},
        {"trace_id": "1" * 32, "span_id": "1234_5678_90abcd"},
        {"trace_id": "1" * 32, "span_id": "1" * 16, "trace_flags": "+1"},
        {
            "trace_id": "1" * 32,
            "span_id": "2" * 16,
            "parent_span_id": "2" * 16,
        },
        {"trace_id": True, "span_id": "1" * 16},
        {"trace_id": "1" * 32, "span_id": "1" * 16, "trace_flags": 256},
    ):
        with pytest.raises(ValueError):
            otel_module.normalize_span_context(invalid)

    with pytest.raises(ValueError):
        otel_module.SpanContextSpec(trace_id=0, span_id=1)
    with pytest.raises(ValueError):
        otel_module.SpanContextSpec(trace_id=1, span_id=2, parent_span_id=2)
    roundtrip = otel_module.SpanContextSpec(
        trace_id=1, span_id=2, is_remote=False
    ).to_dict()
    assert roundtrip["is_remote"] is False
    assert otel_module.normalize_span_context(roundtrip).is_remote is False

    collector, exporter = _make_collector(monkeypatch)
    with caplog.at_level("WARNING", logger=otel_module.__name__):
        collector.record_span(
            "fallback_span",
            10,
            20,
            attributes={"k": "v"},
            span_context={"trace_id": "0" * 32, "span_id": "1" * 16},
        )
    collector.flush()
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "fallback_span"
    assert spans[0].parent is None
    assert "Ignoring invalid span_context" in caplog.text


def test_explicit_span_context_stays_consistent_under_parentbased_always_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "parentbased_always_off")
    collector, exporter = _make_collector(monkeypatch)
    trace_id_hex = "0123456789abcdef0123456789abcdef"
    root_hex = "1111111111111111"
    child_hex = "2222222222222222"

    # Legacy spans without explicit span_context continue honoring OTEL_TRACES_SAMPLER.
    collector.record_span("legacy_dropped", 10, 20, attributes={})
    # Explicit distributed trace with trace_flags=1 exports both root and child consistently.
    collector.record_span(
        "explicit_root",
        100,
        300,
        attributes={},
        span_context={"trace_id": trace_id_hex, "span_id": root_hex, "trace_flags": 1},
    )
    collector.record_span(
        "explicit_child",
        150,
        250,
        attributes={},
        span_context={
            "trace_id": trace_id_hex,
            "span_id": child_hex,
            "parent_span_id": root_hex,
            "trace_flags": 1,
        },
    )
    # Explicit unsampled root + child both drop cleanly.
    collector.record_span(
        "explicit_unsampled_root",
        400,
        500,
        attributes={},
        span_context={
            "trace_id": "fedcba9876543210fedcba9876543210",
            "span_id": "3333333333333333",
            "trace_flags": 0,
        },
    )
    collector.flush()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert set(by_name) == {"explicit_root", "explicit_child"}
    assert by_name["explicit_root"].parent is None
    assert by_name["explicit_child"].parent is not None
    assert f"{by_name['explicit_child'].parent.span_id:016x}" == root_hex
