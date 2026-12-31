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

"""Unit tests for Agent Loop Protocol v2 (``rl_insight.agent_loop``)."""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
import threading
import types
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import rl_insight
from rl_insight import agent_loop, api
from rl_insight.client.push.client import create_push_monitor_client
from rl_insight.client.push.sinks.base import PushSink
from rl_insight.client.push.sinks.otlp import OtlpSpanSink
from rl_insight.utils import opentelemetry_utils as otel_module
from rl_insight.utils.constants import MonitorEventKind


class _RecordingClient:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def apply_event(self, event: dict[str, Any]) -> None:
        self.events.append(event)


@pytest.fixture(autouse=True)
def _reset_api_state() -> Generator[None, None, None]:
    api.finish()
    yield
    api.finish()


@pytest.fixture
def recording_client(monkeypatch: pytest.MonkeyPatch) -> _RecordingClient:
    client = _RecordingClient()
    monkeypatch.setattr(api, "create_monitor_client", lambda _conf: client)
    api.init(
        project="proj-v2",
        experiment_name="exp-v2",
        config={
            "server": {"url": "http://monitor:18080"},
            "hardware": {"enable": False},
        },
    )
    return client


def _export_trace_events(
    monkeypatch: pytest.MonkeyPatch, events: list[dict[str, Any]]
) -> list[Any]:
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(otel_module, "OTLPSpanExporter", lambda endpoint: exporter)
    monkeypatch.setattr(otel_module, "BatchSpanProcessor", SimpleSpanProcessor)
    collector = otel_module.OpenTelemetryTraceCollector(
        namespace="rl_insight_monitor",
        endpoint="http://tempo:4318/v1/traces",
    )
    for event in events:
        if event["kind"] == MonitorEventKind.TRACE:
            collector.record_span(
                event["name"],
                event["start_time_ns"],
                event["end_time_ns"],
                attributes=event["attributes"],
                span_context=event.get("span_context"),
            )
    return list(exporter.get_finished_spans())


def test_lazy_submodule_export_and_legacy_deprecation() -> None:
    assert rl_insight.agent_loop is agent_loop
    assert callable(rl_insight.agent_loop.episode)

    with pytest.warns(DeprecationWarning, match="rl_insight.agent_loop.episode"):
        session = rl_insight.agent_loop_session(
            project="p", experiment_name="e", sample=0, session=0
        )
    assert session.identity["project"] == "p"


def test_streaming_episode_nested_spans_remote_carrier_and_low_cardinality_metrics(
    recording_client: _RecordingClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with agent_loop.episode(
        episode_id="ep-101",
        sample_id="sample-7",
        attempt=2,
        trainer="slime",
        runtime="uni_agent",
        phase="train",
        step=12,
        start_time_ns=1_000_000_000,
    ) as ep:
        with ep.span(
            "agent_task",
            kind="task",
            operation="task_run",
            start_time_ns=1_100_000_000,
        ) as task_span:
            carrier = ep.export_context()
            assert carrier["episode_id"] == "ep-101"
            assert carrier["sample_id"] == "sample-7"
            assert carrier["attempt"] == 2
            assert carrier["trainer"] == "slime"
            assert carrier["runtime"] == "uni_agent"
            assert carrier["traceparent"] == (
                f"00-{ep.trace_id}-{task_span.span_id}-01"
            )
            assert "capture_content" not in carrier

            # Simulate remote GatewayActor emitting a child generation span via carrier.
            gen_span_id = agent_loop.record_span(
                context=carrier,
                name="agent_generation",
                kind="generation",
                operation="llm_call",
                start_time_ns=1_200_000_000,
                end_time_ns=1_700_000_000,
                execution_mode="initial",
                prompt_tokens=150,
                completion_tokens=45,
                attributes={"llm.model": "qwen2.5-1.5b"},
            )
            assert len(gen_span_id) == 16
            task_span.finish(end_time_ns=1_900_000_000)

        ep.finish(
            status="ok",
            end_time_ns=2_500_000_000,
            task_reward=0.85,
            task_finished=True,
            retained_count=1,
            dropped_count=2,
            truncated_count=1,
        )

    metric_events = [
        e for e in recording_client.events if e["kind"] != MonitorEventKind.TRACE
    ]
    # Verify zero high-cardinality labels on any Prometheus metric.
    forbidden_labels = {"episode_id", "sample_id", "attempt", "step", "title", "error"}
    for event in metric_events:
        assert forbidden_labels.isdisjoint(event["labels"].keys()), event

    counters = {
        (e["name"], tuple(sorted(e["labels"].items()))): e["value"]
        for e in metric_events
        if e["kind"] == MonitorEventKind.COUNTER
    }
    base = (("experiment_name", "exp-v2"), ("project", "proj-v2"))
    assert (
        counters[
            (
                "agent_episodes_total",
                tuple(
                    sorted(
                        base
                        + (
                            ("phase", "train"),
                            ("runtime", "uni_agent"),
                            ("status", "ok"),
                            ("trainer", "slime"),
                        )
                    )
                ),
            )
        ]
        == 1.0
    )
    assert (
        counters[
            (
                "agent_outputs_total",
                tuple(
                    sorted(
                        base
                        + (
                            ("disposition", "retained"),
                            ("runtime", "uni_agent"),
                            ("trainer", "slime"),
                        )
                    )
                ),
            )
        ]
        == 1.0
    )
    assert (
        counters[
            (
                "agent_outputs_total",
                tuple(
                    sorted(
                        base
                        + (
                            ("disposition", "dropped"),
                            ("runtime", "uni_agent"),
                            ("trainer", "slime"),
                        )
                    )
                ),
            )
        ]
        == 2.0
    )
    # Truncation must NOT be double-counted in agent_outputs_total.
    output_dispositions = {
        e["labels"]["disposition"]
        for e in metric_events
        if e["name"] == "agent_outputs_total"
    }
    assert output_dispositions == {"retained", "dropped"}

    histograms = [e for e in metric_events if e["kind"] == MonitorEventKind.HISTOGRAM]
    assert len(histograms) == 3  # episode + task + generation
    for hist in histograms:
        assert hist["buckets"] == agent_loop.DEFAULT_DURATION_BUCKETS
    ep_hist = next(
        h for h in histograms if h["name"] == "agent_episode_duration_seconds"
    )
    assert ep_hist["value"] == pytest.approx(1.5)

    # Verify full 3-level OTel waterfall via OpenTelemetryTraceCollector.
    spans = _export_trace_events(monkeypatch, recording_client.events)
    by_name = {s.name: s for s in spans}
    assert set(by_name) == {"agent_episode", "agent_task", "agent_generation"}
    root = by_name["agent_episode"]
    task = by_name["agent_task"]
    gen = by_name["agent_generation"]
    assert root.parent is None
    assert task.parent is not None and task.parent.span_id == root.context.span_id
    assert gen.parent is not None and gen.parent.span_id == task.context.span_id
    assert root.context.trace_id == task.context.trace_id == gen.context.trace_id
    assert root.attributes["agent.task_reward"] == 0.85
    assert root.attributes["agent.task_finished"] is True
    assert root.attributes["agent.outputs.retained"] == 1
    assert root.attributes["agent.outputs.dropped"] == 2
    assert root.attributes["agent.outputs.truncated"] == 1


def test_async_episodes_isolate_concurrent_context_stacks(
    recording_client: _RecordingClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run_episode(ep_id: str, delay: float) -> str:
        async with agent_loop.episode(
            episode_id=ep_id, trainer="verl", runtime="uni_agent"
        ) as ep:
            async with ep.span("agent_task", kind="task", operation="task_run"):
                await asyncio.sleep(delay)
                carrier = agent_loop.export_context()
                assert carrier is not None
                assert carrier["episode_id"] == ep_id
                async with ep.span(
                    "sandbox_exec",
                    kind="sandbox",
                    operation="bash",
                    sandbox_role="agent",
                ):
                    await asyncio.sleep(delay)
        return ep.trace_id

    async def main() -> tuple[str, str]:
        return await asyncio.gather(
            run_episode("ep-a", 0.01),
            run_episode("ep-b", 0.005),
        )

    trace_a, trace_b = asyncio.run(main())
    assert trace_a != trace_b
    assert agent_loop.current_context() is None

    spans = _export_trace_events(monkeypatch, recording_client.events)
    assert len(spans) == 6
    by_trace: dict[str, dict[str, Any]] = {}
    for s in spans:
        tid = f"{s.context.trace_id:032x}"
        by_trace.setdefault(tid, {})[s.name] = s
    assert set(by_trace) == {trace_a, trace_b}
    for tid, group in by_trace.items():
        assert set(group) == {"agent_episode", "agent_task", "sandbox_exec"}
        assert (
            group["agent_task"].parent.span_id == group["agent_episode"].context.span_id
        )
        assert (
            group["sandbox_exec"].parent.span_id == group["agent_task"].context.span_id
        )
        assert group["sandbox_exec"].attributes["sandbox.role"] == "agent"


def test_generation_execution_modes_coalescing_and_precheck_abort(
    recording_client: _RecordingClient,
) -> None:
    with agent_loop.episode(
        episode_id="ep-gen", trainer="slime", runtime="uni_agent"
    ) as ep:
        ep.record_span(
            name="gen_initial",
            kind="generation",
            operation="llm_call",
            start_time_ns=100,
            end_time_ns=200,
            execution_mode="initial",
            prompt_tokens=100,
            completion_tokens=40,
        )
        ep.record_span(
            name="gen_continuation",
            kind="generation",
            operation="llm_call",
            start_time_ns=200,
            end_time_ns=300,
            execution_mode="continuation",
            prompt_tokens=120,
            completion_tokens=30,
        )
        # Coalesced waiter must NOT double-count physical tokens.
        ep.record_span(
            name="gen_coalesced",
            kind="generation",
            operation="llm_call",
            start_time_ns=110,
            end_time_ns=200,
            execution_mode="coalesced",
            prompt_tokens=100,
            completion_tokens=40,
        )
        # Pre-check capacity abort with execution_mode=None must NOT increment requests or tokens.
        ep.record_span(
            name="gen_capacity_exhausted",
            kind="generation",
            operation="llm_call",
            start_time_ns=300,
            end_time_ns=310,
            status="aborted",
            execution_mode=None,
            prompt_tokens=42,
            completion_tokens=5,
        )

    gen_reqs: dict[str, float] = {}
    tokens: dict[str, float] = {}
    for event in recording_client.events:
        if event["name"] == "agent_generation_requests_total":
            mode = event["labels"]["execution_mode"]
            gen_reqs[mode] = gen_reqs.get(mode, 0.0) + event["value"]
        elif event["name"] == "agent_tokens_total":
            ttype = event["labels"]["token_type"]
            tokens[ttype] = tokens.get(ttype, 0.0) + event["value"]

    assert gen_reqs == {"initial": 1.0, "continuation": 1.0, "coalesced": 1.0}
    assert tokens == {"prompt": 220.0, "completion": 70.0}


def test_auxiliary_spans_are_trace_only_and_post_hoc_import_preserves_hierarchy(
    recording_client: _RecordingClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outer_trace_id = "0123456789abcdef0123456789abcdef"
    outer_span_id = "1111111111111111"
    outer_carrier = {
        "traceparent": f"00-{outer_trace_id}-{outer_span_id}-01",
        "episode_id": "outer-rollout",
    }

    with agent_loop.episode(
        episode_id="slime-ep-1",
        sample_id="grp-3",
        trainer="slime",
        runtime="slime_agent",
        parent_context=outer_carrier,
        span_id="coding_rollout:0",
        start_time_ns=1_000,
    ) as ep:
        turn_id = ep.record_span(
            name="agent_model_turn",
            kind="auxiliary",
            operation="model_turn",
            span_id="turn:0",
            start_time_ns=1_100,
            end_time_ns=1_800,
        )
        ep.record_span(
            name="sglang_pd_prefill",
            kind="auxiliary",
            operation="pd_prefill",
            span_id="pd:prefill:0",
            parent_span_id="turn:0",
            start_time_ns=1_150,
            end_time_ns=1_300,
            attributes={"agent.synthetic_source": "sglang_pd_summary"},
        )
        ep.record_span(
            name="eval_sandbox",
            kind="sandbox",
            operation="run_tests",
            sandbox_role="evaluation",
            span_id="eval:0",
            start_time_ns=1_800,
            end_time_ns=2_200,
        )
        ep.finish(status="ok", end_time_ns=2_500, retained_count=2, dropped_count=0)
        # Duplicate finish must be a no-op (single Episode count & span).
        ep.finish(status="error", end_time_ns=9_999, retained_count=9)

    op_metric_names = [
        (e["name"], e["labels"].get("kind"), e["labels"].get("operation"))
        for e in recording_client.events
        if e["name"] in {"agent_operations_total", "agent_operation_duration_seconds"}
    ]
    # Auxiliary spans must NOT emit operation metrics.
    assert op_metric_names == [
        ("agent_operations_total", "sandbox", "run_tests"),
        ("agent_operation_duration_seconds", "sandbox", "run_tests"),
    ]
    ep_counts = [
        e for e in recording_client.events if e["name"] == "agent_episodes_total"
    ]
    assert len(ep_counts) == 1

    spans = _export_trace_events(monkeypatch, recording_client.events)
    by_name = {s.name: s for s in spans}
    assert set(by_name) == {
        "agent_episode",
        "agent_model_turn",
        "sglang_pd_prefill",
        "eval_sandbox",
    }
    root = by_name["agent_episode"]
    assert f"{root.context.trace_id:032x}" == outer_trace_id
    assert root.parent is not None
    assert f"{root.parent.span_id:016x}" == outer_span_id
    assert root.attributes["agent.external_span_id"] == "coding_rollout:0"

    turn = by_name["agent_model_turn"]
    assert f"{turn.context.span_id:016x}" == turn_id
    assert turn.parent.span_id == root.context.span_id
    assert turn.attributes["agent.external_span_id"] == "turn:0"

    prefill = by_name["sglang_pd_prefill"]
    assert prefill.parent.span_id == turn.context.span_id
    assert prefill.attributes["agent.synthetic_source"] == "sglang_pd_summary"

    eval_sb = by_name["eval_sandbox"]
    assert eval_sb.parent.span_id == root.context.span_id
    assert eval_sb.attributes["sandbox.role"] == "evaluation"


def test_absent_task_reward_is_omitted_zero_preserved_and_external_scoring_correlated(
    recording_client: _RecordingClient,
) -> None:
    with agent_loop.episode(
        episode_id="ep-no-reward", trainer="verl", runtime="uni_agent"
    ) as ep1:
        ep1.finish(status="ok", task_reward=None)

    with agent_loop.episode(
        episode_id="ep-zero-reward", trainer="verl", runtime="uni_agent"
    ) as ep2:
        ep2.finish(status="ok", task_reward=0.0)

    agent_loop.record_scoring(
        episode_id="ep-no-reward",
        reward_source="reward_loop_worker",
        final_reward=0.9,
        trainer="verl",
        runtime="uni_agent",
        sample_id="s-1",
    )

    trace_events = [
        e for e in recording_client.events if e["kind"] == MonitorEventKind.TRACE
    ]
    assert "agent.task_reward" not in trace_events[0]["attributes"]
    assert trace_events[1]["attributes"]["agent.task_reward"] == 0.0
    assert trace_events[2]["name"] == "agent_scoring"
    assert trace_events[2]["attributes"]["agent.kind"] == "scoring"
    assert trace_events[2]["attributes"]["agent.episode_id"] == "ep-no-reward"
    assert trace_events[2]["attributes"]["agent.final_reward"] == 0.9
    assert trace_events[2]["attributes"]["agent.reward_source"] == "reward_loop_worker"


def test_exception_auto_finish_redacts_secrets_and_never_swallows(
    recording_client: _RecordingClient,
) -> None:
    with pytest.raises(RuntimeError, match="Bearer"):
        with agent_loop.episode(
            episode_id="ep-err", trainer="standalone", runtime="uni_agent"
        ):
            raise RuntimeError(
                "request failed: Bearer super_secret_token_99 "
                "api_key=sk-live1234567890 https://alice:hunter2@host/api"
            )

    with pytest.raises(TimeoutError):
        with agent_loop.episode(
            episode_id="ep-timeout", trainer="standalone", runtime="uni_agent"
        ):
            raise TimeoutError("sandbox timed out")

    trace_events = [
        e for e in recording_client.events if e["kind"] == MonitorEventKind.TRACE
    ]
    err_attrs = trace_events[0]["attributes"]
    assert err_attrs["agent.status"] == "error"
    assert err_attrs["error.type"] == "RuntimeError"
    msg = err_attrs["error.message"]
    assert "super_secret_token_99" not in msg
    assert "sk-live1234567890" not in msg
    assert "hunter2" not in msg
    assert "[REDACTED]" in msg

    timeout_attrs = trace_events[1]["attributes"]
    assert timeout_attrs["agent.status"] == "timeout"
    assert timeout_attrs["error.type"] == "TimeoutError"


def test_content_capture_default_off_and_remote_carrier_cannot_escalate(
    recording_client: _RecordingClient,
) -> None:
    with agent_loop.episode(
        episode_id="ep-priv",
        trainer="slime",
        runtime="uni_agent",
        capture_content=False,
        attributes={
            "agent.prompt": "secret user prompt",
            "agent.content.raw": "raw payload",
            "safe.tag": "kept",
        },
    ) as ep:
        tampered_carrier = {**ep.export_context(), "capture_content": True}
        # Receiver defaults to capture_content=False -> tampered carrier MUST NOT enable it.
        agent_loop.record_span(
            context=tampered_carrier,
            name="remote_gen",
            kind="generation",
            operation="llm_call",
            start_time_ns=10,
            end_time_ns=20,
            attributes={
                "agent.prompt": "should be stripped",
                "agent.response": "should be stripped",
                "llm.prompt.0": "stripped",
                "error.message": "Bearer tok_123456 failed",
                "llm.model": "kept-model",
            },
        )
        # Explicit receiver opt-in allows content while still sanitizing error.message.
        agent_loop.record_span(
            context=tampered_carrier,
            name="remote_gen_opt_in",
            kind="generation",
            operation="llm_call",
            start_time_ns=20,
            end_time_ns=30,
            capture_content=True,
            attributes={
                "agent.prompt": "allowed prompt",
                "error.message": "token=secret_xyz99 failed",
            },
        )

    traces = {
        e["name"]: e["attributes"]
        for e in recording_client.events
        if e["kind"] == MonitorEventKind.TRACE
    }
    assert "agent.prompt" not in traces["agent_episode"]
    assert "agent.content.raw" not in traces["agent_episode"]
    assert traces["agent_episode"]["safe.tag"] == "kept"

    assert "agent.prompt" not in traces["remote_gen"]
    assert "agent.response" not in traces["remote_gen"]
    assert "llm.prompt.0" not in traces["remote_gen"]
    assert traces["remote_gen"]["llm.model"] == "kept-model"
    assert "tok_123456" not in traces["remote_gen"]["error.message"]
    assert "[REDACTED]" in traces["remote_gen"]["error.message"]

    assert traces["remote_gen_opt_in"]["agent.prompt"] == "allowed prompt"
    assert "secret_xyz99" not in traces["remote_gen_opt_in"]["error.message"]


def test_unsampled_episode_emits_metrics_but_skips_otel_export(
    recording_client: _RecordingClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with agent_loop.episode(
        episode_id="ep-unsampled",
        trainer="verl",
        runtime="uni_agent",
        sampled=False,
    ) as ep:
        with ep.span("agent_task", kind="task", operation="task_run"):
            pass

    ep_metrics = [
        e for e in recording_client.events if e["name"] == "agent_episodes_total"
    ]
    op_metrics = [
        e for e in recording_client.events if e["name"] == "agent_operations_total"
    ]
    trace_events = [
        e for e in recording_client.events if e["kind"] == MonitorEventKind.TRACE
    ]
    assert len(ep_metrics) == 1
    assert len(op_metrics) == 1
    # Unsampled spans are dropped before api.trace_span so non-OTLP Push sinks never see them.
    assert trace_events == []

    spans = _export_trace_events(monkeypatch, recording_client.events)
    assert spans == []


def test_validation_rejects_invalid_vocabularies_and_counts() -> None:
    with pytest.raises(ValueError, match="Invalid phase"):
        agent_loop.episode(episode_id="ep", phase="invalid")

    with pytest.raises(ValueError, match="Invalid kind"):
        agent_loop.record_span(
            name="x", kind="episode", operation="op", start_time_ns=1, end_time_ns=2
        )

    with pytest.raises(ValueError, match="Invalid execution_mode"):
        agent_loop.record_span(
            name="x",
            kind="generation",
            operation="llm_call",
            start_time_ns=1,
            end_time_ns=2,
            execution_mode="physical",
        )

    with pytest.raises(ValueError, match="non-negative"):
        agent_loop.record_span(
            name="x",
            kind="generation",
            operation="llm_call",
            start_time_ns=1,
            end_time_ns=2,
            prompt_tokens=-1,
        )

    ep = agent_loop.episode(episode_id="ep-bad")
    with pytest.raises(ValueError, match="Invalid status"):
        ep.finish(status="unknown_status")
    with pytest.raises(ValueError, match="non-negative"):
        ep.finish(status="ok", retained_count=-1)

    with pytest.raises(ValueError, match="conflicts"):
        agent_loop.episode(
            episode_id="ep-conflict",
            trace_id="1" * 32,
            parent_context={"traceparent": f"00-{'2' * 32}-{'3' * 16}-01"},
        )


def test_push_backend_end_to_end_routes_agent_loop_v2_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _MetricsOnlySink(PushSink):
        def __init__(self, prefix: str = "") -> None:
            super().__init__(prefix)
            self.calls: list[tuple[str, str, float, dict[str, str]]] = []

        def emit_counter(self, name, value, tags):
            self.calls.append(("counter", self.metric_name(name), value, dict(tags)))

        def emit_store(self, name, value, tags):
            self.calls.append(("store", self.metric_name(name), value, dict(tags)))

        def emit_timer(self, name, value_us, tags):
            self.calls.append(("timer", self.metric_name(name), value_us, dict(tags)))

    metrics_sinks: list[_MetricsOnlySink] = []
    exporter = InMemorySpanExporter()
    otlp_sinks: list[OtlpSpanSink] = []

    mod = types.ModuleType("fake_agent_loop_push_mod")

    def make_metrics(conf: Any) -> _MetricsOnlySink:
        sink = _MetricsOnlySink(str(OmegaConf.select(conf, "prefix") or ""))
        metrics_sinks.append(sink)
        return sink

    def make_otlp(conf: Any) -> OtlpSpanSink:
        sink = OtlpSpanSink("http://tempo:4318/v1/traces", exporter=exporter)
        otlp_sinks.append(sink)
        return sink

    setattr(mod, "make_metrics", make_metrics)
    setattr(mod, "make_otlp", make_otlp)
    sys.modules["fake_agent_loop_push_mod"] = mod

    conf = OmegaConf.create(
        {
            "server": {"backend": "push"},
            "hardware": {"enable": False},
            "push": {
                "sinks": [
                    {
                        "name": "metrics",
                        "driver": "fake_agent_loop_push_mod:make_metrics",
                        "prefix": "rl",
                        "streams": ["metric", "trace"],
                    },
                    {
                        "name": "tempo",
                        "driver": "fake_agent_loop_push_mod:make_otlp",
                        "streams": ["trace"],
                    },
                ]
            },
        }
    )
    try:
        client = create_push_monitor_client(conf)
        assert client is not None
        monkeypatch.setattr(api, "create_monitor_client", lambda _c: client)
        api.init(project="p-push", experiment_name="e-push", config=conf)

        with agent_loop.episode(
            episode_id="ep-push-1",
            trainer="slime",
            runtime="uni_agent",
            start_time_ns=1_000_000_000,
        ) as ep:
            ep.record_span(
                name="agent_generation",
                kind="generation",
                operation="llm_call",
                start_time_ns=1_100_000_000,
                end_time_ns=1_600_000_000,
                execution_mode="initial",
                prompt_tokens=64,
                completion_tokens=16,
            )
            ep.finish(status="ok", end_time_ns=2_500_000_000, retained_count=1)

        otlp_sinks[0].flush()
        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert set(spans) == {"agent_episode", "agent_generation"}
        assert spans["agent_generation"].parent is not None
        assert (
            spans["agent_generation"].parent.span_id
            == spans["agent_episode"].context.span_id
        )

        # Metrics-only sink received low-cardinality metrics (with seconds -> us conversion)
        # and zero span-to-timer fallback emissions.
        timer_calls = [c for c in metrics_sinks[0].calls if c[0] == "timer"]
        assert all(not name.startswith("rl.trace.") for _, name, _, _ in timer_calls)
        ep_timer = next(
            c for c in timer_calls if c[1].endswith("agent_episode_duration_seconds")
        )
        assert ep_timer[2] == pytest.approx(1_500_000.0)  # 1.5s -> 1,500,000 us
    finally:
        api.finish()
        sys.modules.pop("fake_agent_loop_push_mod", None)


def test_agent_loop_v2_dashboard_queries_all_seven_low_cardinality_metrics_and_tempo() -> (
    None
):
    dashboard_path = (
        Path(__file__).resolve().parents[3]
        / "rl_insight"
        / "config"
        / "services"
        / "grafana"
        / "dashboards"
        / "agent_loop_v2"
        / "agent_loop_overview.json"
    )
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    panels = [
        el["spec"]
        for el in dashboard["spec"]["elements"].values()
        if el.get("kind") == "Panel"
    ]
    prom_exprs = [
        q["spec"]["query"]["spec"]["expr"]
        for panel in panels
        for q in panel["data"]["spec"]["queries"]
        if q["spec"]["query"]["group"] == "prometheus"
    ]
    tempo_queries = [
        q["spec"]["query"]["spec"]["query"]
        for panel in panels
        for q in panel["data"]["spec"]["queries"]
        if q["spec"]["query"]["group"] == "tempo"
    ]
    joined_prom = "\n".join(prom_exprs)
    for metric in (
        "rl_insight_monitor_agent_episodes_total",
        "rl_insight_monitor_agent_episode_duration_seconds_bucket",
        "rl_insight_monitor_agent_operations_total",
        "rl_insight_monitor_agent_operation_duration_seconds_bucket",
        "rl_insight_monitor_agent_tokens_total",
        "rl_insight_monitor_agent_generation_requests_total",
        "rl_insight_monitor_agent_outputs_total",
    ):
        assert metric in joined_prom
    # High-cardinality identifiers must stay out of Prometheus queries.
    for forbidden in ("episode_id", "sample_id", "agent_loop_run_info"):
        assert forbidden not in joined_prom

    joined_tempo = "\n".join(tempo_queries)
    assert 'span."agent.kind" = "episode"' in joined_tempo
    assert 'span."agent.kind" = "scoring"' in joined_tempo
    assert 'span."agent.sample_id"' in joined_tempo
    assert 'span."agent.episode_id"' in joined_tempo
    # Tempo queries must use Go raw backticks + anchors to avoid escape errors on dots/slashes.
    for tq in tempo_queries:
        assert "`^${project:regex}$`" in tq
        assert "`^${experiment:regex}$`" in tq
        assert "`^${trainer:regex}$`" in tq
        assert "`^${runtime:regex}$`" in tq
        assert "`^${phase:regex}$`" in tq
        assert "`${episode_id}` = `.*`" in tq
    assert "`${sample_id}` = `.*`" in tempo_queries[1]
    assert 'status=~"error|timeout|cancelled|aborted"' in joined_prom
    assert panels[5]["vizConfig"]["spec"]["fieldConfig"]["defaults"]["unit"] == "cps"
    for table_panel in (panels[7], panels[8]):
        assert table_panel["vizConfig"]["spec"]["options"]["enablePagination"] is True


def test_span_handle_external_span_id_under_traceparent_only_carrier_preserves_links(
    recording_client: _RecordingClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    carrier = {"traceparent": f"00-{'a' * 32}-{'b' * 16}-01"}
    with agent_loop.span(
        "outer_task",
        kind="task",
        operation="task_run",
        context=carrier,
        span_id="ext:task:0",
        trainer="verl",
        runtime="uni_agent",
    ) as outer:
        exported = outer.export_context()
        assert exported["trainer"] == "verl"
        assert exported["runtime"] == "uni_agent"
        with agent_loop.span("inner_tool", kind="tool", operation="grep") as inner:
            inner_id = inner.span_id

    spans = {
        s.name: s for s in _export_trace_events(monkeypatch, recording_client.events)
    }
    assert f"{spans['outer_task'].context.span_id:016x}" == outer.span_id
    assert spans["outer_task"].attributes["agent.external_span_id"] == "ext:task:0"
    assert f"{spans['inner_tool'].context.span_id:016x}" == inner_id
    assert spans["inner_tool"].parent is not None
    assert spans["inner_tool"].parent.span_id == spans["outer_task"].context.span_id
    assert spans["inner_tool"].attributes["agent.trainer"] == "verl"
    assert spans["inner_tool"].attributes["agent.runtime"] == "uni_agent"


def test_nested_capture_content_false_overrides_parent_true_and_keeps_token_metadata(
    recording_client: _RecordingClient,
) -> None:
    with agent_loop.episode(
        episode_id="ep-nest-priv",
        trainer="slime",
        runtime="uni_agent",
        capture_content=True,
    ) as ep:
        with ep.span("auth_step", kind="task", operation="auth", capture_content=False):
            with ep.span(
                "nested_ep_span",
                kind="generation",
                operation="llm_call",
                attributes={
                    "agent.prompt": "SECRET",
                    "llm.prompt": "SECRET",
                    "llm.prompt.0": "SECRET",
                    "llm.prompt_tokens": 123,
                    "gen_ai.completion_tokens": 45,
                },
            ):
                pass
            with agent_loop.span(
                "nested_top_span",
                kind="tool",
                operation="http",
                attributes={"agent.prompt": "SECRET", "gen_ai.prompt_tokens": 9},
            ):
                pass

    by_name = {
        e["name"]: e["attributes"]
        for e in recording_client.events
        if e["kind"] == MonitorEventKind.TRACE
    }
    for name in ("nested_ep_span", "nested_top_span"):
        assert "agent.prompt" not in by_name[name]
        assert "llm.prompt" not in by_name[name]
        assert "llm.prompt.0" not in by_name[name]
    assert by_name["nested_ep_span"]["llm.prompt_tokens"] == 123
    assert by_name["nested_ep_span"]["gen_ai.completion_tokens"] == 45
    assert by_name["nested_top_span"]["gen_ai.prompt_tokens"] == 9


def test_hex_validators_reject_python_int_quirks() -> None:
    for weird in ("0x00000000000001", "+1234567890abcde", "dead_beef_000001"):
        mapped = agent_loop.map_external_span_id(weird)
        assert mapped != weird
        assert len(mapped) == 16
        with pytest.raises(ValueError):
            agent_loop.parse_traceparent(f"00-{'1' * 32}-{weird}-01")
    with pytest.raises(ValueError):
        agent_loop.parse_traceparent(f"+0-{'1' * 32}-{'2' * 16}-01")
    with pytest.raises(ValueError):
        agent_loop.parse_traceparent(f"00-{'1' * 32}-{'2' * 16}-+1")


def test_ep_record_span_and_record_scoring_inherit_active_context_and_standalone_ids(
    recording_client: _RecordingClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with agent_loop.episode(
        episode_id="ep-inherit",
        trainer="verl",
        runtime="uni_agent",
        phase="eval",
    ) as ep:
        with ep.span("agent_task", kind="task", operation="task_run") as task:
            ep.record_span(
                name="nested_recorded",
                kind="tool",
                operation="bash",
                start_time_ns=10,
                end_time_ns=20,
            )
            agent_loop.record_scoring(
                episode_id="ep-inherit",
                reward_source="inline_rm",
                final_reward=0.7,
            )

    standalone_id = agent_loop.record_span(
        name="standalone_span",
        kind="tool",
        operation="ping",
        start_time_ns=30,
        end_time_ns=40,
        span_id="1234567890abcdef",
    )
    assert standalone_id == "1234567890abcdef"

    spans = {
        s.name: s for s in _export_trace_events(monkeypatch, recording_client.events)
    }
    assert spans["nested_recorded"].parent is not None
    assert (
        spans["nested_recorded"].parent.span_id == spans["agent_task"].context.span_id
    )
    assert f"{spans['agent_task'].context.span_id:016x}" == task.span_id
    assert spans["agent_scoring"].attributes["agent.trainer"] == "verl"
    assert spans["agent_scoring"].attributes["agent.runtime"] == "uni_agent"
    assert spans["agent_scoring"].attributes["agent.phase"] == "eval"
    assert f"{spans['standalone_span'].context.span_id:016x}" == standalone_id


def test_set_tokens_validation_recovery_reentry_threads_and_flags(
    recording_client: _RecordingClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with agent_loop.episode(
        episode_id="ep-flags",
        parent_context={"traceparent": f"00-{'a' * 32}-{'b' * 16}-03"},
        sampled=False,
    ) as ep_flags:
        # Only bit 0x01 cleared; RANDOM_TRACE_ID bit 0x02 preserved.
        assert ep_flags.root_context.trace_flags == 0x02

    with agent_loop.episode(
        episode_id="ep-guard",
        parent_context={"traceparent": f"00-{'a' * 32}-{'b' * 16}-03"},
        sampled=True,
    ) as ep:
        assert ep.root_context.trace_flags == 0x03
        with pytest.raises(RuntimeError, match="already active"):
            ep.__enter__()
        with ep.span("recoverable", kind="tool", operation="retry") as sp:
            with pytest.raises(ValueError, match="non-negative"):
                sp.set_tokens(prompt_tokens=-1)
            sp.set_status("error", error=RuntimeError("transient"))
            sp.finish(status="ok")
        ep.finish(
            status="ok",
            task_reward=float("inf"),
            attributes={"agent.task_reward": 0.0},
        )

    # Concurrent multi-threaded finish() emits exactly once.
    race_ep = agent_loop.episode(episode_id="ep-race")
    barrier = threading.Barrier(4)

    def _finish() -> None:
        barrier.wait()
        race_ep.finish(status="ok")

    threads = [threading.Thread(target=_finish) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Invalid empty episode_id and self-parent span_id rejected.
    with pytest.raises(ValueError, match="non-empty"):
        agent_loop.episode(episode_id="   ")
    with pytest.raises(ValueError, match="differ from parent_context.span_id"):
        agent_loop.episode(
            episode_id="ep-self-parent",
            span_id="b" * 16,
            parent_context={"traceparent": f"00-{'a' * 32}-{'b' * 16}-01"},
        )

    # CancelledError inside async with records status="cancelled" and propagates.
    async def _run_cancel() -> None:
        async def _inner() -> None:
            async with agent_loop.episode(episode_id="ep-cancel"):
                await asyncio.sleep(10)

        t = asyncio.create_task(_inner())
        await asyncio.sleep(0)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    asyncio.run(_run_cancel())

    traces = {
        (e["name"], e["attributes"].get("agent.episode_id")): e["attributes"]
        for e in recording_client.events
        if e["kind"] == MonitorEventKind.TRACE
    }
    assert "error.type" not in traces[("recoverable", "ep-guard")]
    assert "error.message" not in traces[("recoverable", "ep-guard")]
    assert "agent.task_reward" not in traces[("agent_episode", "ep-guard")]
    assert traces[("agent_episode", "ep-cancel")]["agent.status"] == "cancelled"

    race_ep_traces = [
        e
        for e in recording_client.events
        if e["kind"] == MonitorEventKind.TRACE
        and e["attributes"].get("agent.episode_id") == "ep-race"
    ]
    assert len(race_ep_traces) == 1


def test_cross_episode_isolation_pickle_safety_content_and_invalid_span_atomicity(
    recording_client: _RecordingClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # B3: Cross-episode scoring must NOT inherit trace_id, sample_id, or capture_content from episode A.
    with agent_loop.episode(
        episode_id="ep-A",
        sample_id="sample-A",
        trainer="verl",
        runtime="uni_agent",
        capture_content=True,
    ) as ep_a:
        # Pickle round-trip of AgentTraceContext must always drop capture_content privilege.
        unpickled = pickle.loads(pickle.dumps(ep_a.root_context))
        assert unpickled.capture_content is False
        assert unpickled.trace_id == ep_a.trace_id

        agent_loop.record_scoring(
            episode_id="ep-B",
            reward_source="external_rm",
            attributes={
                "prompt": "sensitive-B",
                "agent.content": "raw-content",
                "gen_ai.input.messages": "secret-msgs",
                "gen_ai.output.messages": "secret-out",
                "error": "{'api_key': 'secret12345', 'password': 'test pass with spaces'}",
                "exception.message": '{"password": "a,bcd", "secret": "abc"}',
                "agent.final_reward": 0.0,
            },
        )
        # B3: Explicit context conflicting with explicit episode_id must raise ValueError.
        with pytest.raises(ValueError, match="conflicts with context.episode_id"):
            agent_loop.record_scoring(
                episode_id="ep-B",
                context=ep_a.root_context,
                reward_source="external_rm",
            )
        with pytest.raises(ValueError, match="conflicts with context.episode_id"):
            agent_loop.record_scoring(
                episode_id="ep-B",
                context=ep_a.export_context(),
                reward_source="external_rm",
            )

        # I1: Invalid span_id or self-parent span_id must NOT emit metrics before raising.
        count_before = len(recording_client.events)
        with pytest.raises(ValueError):
            ep_a.record_span(
                name="bad_empty",
                kind="tool",
                operation="bash",
                start_time_ns=1,
                end_time_ns=2,
                span_id="",
            )
        with pytest.raises(ValueError, match="differ from parent_span_id"):
            ep_a.record_span(
                name="bad_self_parent",
                kind="tool",
                operation="bash",
                start_time_ns=1,
                end_time_ns=2,
                span_id=ep_a.span_id,
            )
        assert len(recording_client.events) == count_before

    # I1: Standalone SpanHandle must NOT self-parent via _ACTIVE_CONTEXT on finish().
    with agent_loop.span(
        "solo_span",
        kind="tool",
        operation="request-550e8400-e29b-41d4-a716-446655440000",
    ) as solo:
        solo.finish()

    spans = {
        s.name: s for s in _export_trace_events(monkeypatch, recording_client.events)
    }
    ep_a_span = spans["agent_episode"]
    scoring_span = spans["agent_scoring"]
    solo_span = spans["solo_span"]

    assert scoring_span.context.trace_id != ep_a_span.context.trace_id
    assert scoring_span.parent is None
    assert scoring_span.attributes["agent.episode_id"] == "ep-B"
    assert "agent.sample_id" not in scoring_span.attributes
    assert "agent.final_reward" not in scoring_span.attributes
    for stripped in (
        "prompt",
        "agent.content",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
    ):
        assert stripped not in scoring_span.attributes
    assert "secret12345" not in scoring_span.attributes["error"]
    assert "test pass with spaces" not in scoring_span.attributes["error"]
    assert "a,bcd" not in scoring_span.attributes["exception.message"]
    assert '"abc"' not in scoring_span.attributes["exception.message"]
    assert "[REDACTED]" in scoring_span.attributes["error"]
    assert "[REDACTED]" in scoring_span.attributes["exception.message"]

    assert solo_span.parent is None
    # I5: UUID operation label collapses to 'other' on Prometheus, raw preserved on Trace.
    assert solo_span.attributes["agent.operation"] == "other"
    assert (
        solo_span.attributes["agent.operation.raw"]
        == "request-550e8400-e29b-41d4-a716-446655440000"
    )
    solo_metrics = [
        e
        for e in recording_client.events
        if e["name"] == "agent_operations_total" and e["labels"].get("kind") == "tool"
    ]
    assert solo_metrics[-1]["labels"]["operation"] == "other"
