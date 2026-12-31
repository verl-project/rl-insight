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

"""Unit tests for Prometheus metrics and target registration."""

from __future__ import annotations

import multiprocessing
from functools import partial
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import yaml
from omegaconf import OmegaConf
from prometheus_client import CollectorRegistry, Gauge, make_wsgi_app

from rl_insight import api
from rl_insight.utils import prometheus_utils as prometheus_module
from rl_insight.utils.protocol import RunContext


def _register_target_in_process(
    config_file: str, targets_file: str, start_event, index: int
) -> None:
    store = prometheus_module.PrometheusTargetStore(
        config_file, 9090, targets_file=targets_file
    )
    start_event.wait()
    store.register(
        "trainers",
        [prometheus_module.PrometheusTarget(f"host-{index}:9000")],
    )


def _samples(collector: Any) -> dict[str, Any]:
    return {
        sample.name: sample
        for metric in collector.collect()
        for sample in metric.samples
    }


def test_metric_registry_should_store_real_samples_when_all_metric_types_are_recorded() -> (
    None
):
    registry = prometheus_module.MetricRegistry(namespace="monitor_ut")
    registry.count(
        "steps", "Steps", 2, defaults={"worker": "old"}, labels={"worker": "w0"}
    )
    registry.value("reward", "Reward", 1.5, labels={"worker": "w0"})
    registry.distribution(
        "latency", "Latency", 12, labels={"worker": "w0"}, buckets=(10, 20)
    )

    counter = _samples(next(iter(registry._counters.values())))
    gauge = _samples(next(iter(registry._gauges.values())))
    histogram = _samples(next(iter(registry._histograms.values())))
    assert counter["monitor_ut_steps_total"].value == 2
    assert counter["monitor_ut_steps_total"].labels == {"worker": "w0"}
    assert gauge["monitor_ut_reward"].value == 1.5
    assert histogram["monitor_ut_latency_count"].value == 1
    assert histogram["monitor_ut_latency_sum"].value == 12


def test_metric_registry_should_warn_once_on_mismatched_histogram_buckets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = prometheus_module.MetricRegistry(namespace="monitor_ut_buckets")
    with caplog.at_level("WARNING", logger=prometheus_module.logger.name):
        registry.distribution(
            "ep_duration",
            "Duration",
            1.5,
            labels={"phase": "train"},
            buckets=(1.0, 5.0, 1800.0),
        )
        registry.distribution(
            "ep_duration",
            "Duration",
            2.0,
            labels={"phase": "train"},
            buckets=(1.0, 5.0, 1800.0, float("inf")),
        )
        assert not caplog.records

        registry.distribution(
            "ep_duration",
            "Duration",
            3.0,
            labels={"phase": "train"},
            buckets=(0.5, 2.0),
        )
        registry.distribution(
            "ep_duration",
            "Duration",
            4.0,
            labels={"phase": "train"},
            buckets=(0.5, 2.0),
        )

    warnings = [
        r.message
        for r in caplog.records
        if "already registered with buckets" in r.message
    ]
    assert len(warnings) == 1
    histogram = _samples(next(iter(registry._histograms.values())))
    assert histogram["monitor_ut_buckets_ep_duration_count"].value == 4

    for bad_buckets in (
        (),
        (5.0, 1.0),
        (1.0, 1.0),
        (float("inf"), 1.0),
        (1.0, float("inf"), float("inf")),
        (float("nan"),),
        (float("-inf"), 1.0),
        (True,),
    ):
        with pytest.raises(ValueError):
            registry.distribution("bad_hist", "Bad", 1.0, buckets=bad_buckets)


@pytest.mark.parametrize(
    "accept",
    [
        "text/plain; version=0.0.4",
        "application/openmetrics-text; version=1.0.0",
    ],
)
def test_metric_registry_should_escape_names_for_legacy_scrapers(
    monkeypatch: pytest.MonkeyPatch, accept: str
) -> None:
    collectors = CollectorRegistry()
    monkeypatch.setattr(prometheus_module, "Gauge", partial(Gauge, registry=collectors))
    registry = prometheus_module.MetricRegistry()
    registry.value("train_loss", "Training loss", 0.5)
    registry.value(
        "val-aux_openai_gsm8k_reward_mean@1",
        "Validation reward",
        0.17,
        labels={"dataset": "openai/gsm8k"},
    )

    start_response = MagicMock()
    body = b"".join(
        make_wsgi_app(collectors)(
            {
                "REQUEST_METHOD": "GET",
                "PATH_INFO": "/metrics",
                "QUERY_STRING": "",
                "HTTP_ACCEPT": accept,
            },
            start_response,
        )
    ).decode()

    assert start_response.call_args.args[0] == "200 OK"
    assert "train_loss 0.5\n" in body
    assert 'val_aux_openai_gsm8k_reward_mean_1{dataset="openai/gsm8k"} 0.17\n' in body


def test_register_should_write_file_sd_targets_without_changing_main_config(
    tmp_path,
) -> None:
    config_file = tmp_path / "prometheus.yml"
    original_config = {"global": {"scrape_interval": "10s"}}
    config_file.write_text(yaml.safe_dump(original_config), encoding="utf-8")
    store = prometheus_module.PrometheusTargetStore(config_file, 9090)

    result = store.register(
        "trainers",
        [
            prometheus_module.PrometheusTarget("host-a:9000", {"rank": 0}),
            prometheus_module.PrometheusTarget("host-b:9000"),
        ],
    )

    targets_file = tmp_path / "prometheus-targets.yml"
    saved = yaml.safe_load(targets_file.read_text(encoding="utf-8"))
    assert result["target_count"] == 2
    assert yaml.safe_load(config_file.read_text(encoding="utf-8")) == original_config
    assert saved == [
        {
            "targets": ["host-a:9000"],
            "labels": {"rl_insight_job": "trainers", "rank": "0"},
        },
        {
            "targets": ["host-b:9000"],
            "labels": {"rl_insight_job": "trainers"},
        },
    ]

    store.register(
        "trainers",
        [prometheus_module.PrometheusTarget("host-b:9000", {"rank": 1})],
    )
    saved = yaml.safe_load(targets_file.read_text(encoding="utf-8"))
    assert saved[1] == {
        "targets": ["host-b:9000"],
        "labels": {"rl_insight_job": "trainers", "rank": "1"},
    }


def test_reload_should_post_to_local_prometheus_when_store_is_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    response = MagicMock()
    session_mock = MagicMock()
    session_mock.post = MagicMock(return_value=response)
    session_mock.__enter__ = MagicMock(return_value=session_mock)
    session_mock.__exit__ = MagicMock(return_value=False)
    monkeypatch.setattr(
        prometheus_module.requests, "Session", MagicMock(return_value=session_mock)
    )
    monkeypatch.setattr(
        prometheus_module, "local_addresses", lambda: {"loopback": "127.0.0.1"}
    )
    store = prometheus_module.PrometheusTargetStore(tmp_path / "prometheus.yml", 9090)

    assert store.reload() is True
    session_mock.post.assert_called_once_with(
        "http://127.0.0.1:9090/-/reload", timeout=5
    )
    response.raise_for_status.assert_called_once_with()


def test_register_should_preserve_concurrent_cross_process_updates(tmp_path) -> None:
    config_file = tmp_path / "prometheus.yml"
    targets_file = tmp_path / "prometheus-targets.yml"
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    processes = [
        context.Process(
            target=_register_target_in_process,
            args=(str(config_file), str(targets_file), start_event, index),
        )
        for index in range(8)
    ]

    for process in processes:
        process.start()
    start_event.set()
    for process in processes:
        process.join(timeout=10)

    assert [process.exitcode for process in processes] == [0] * len(processes)
    saved = yaml.safe_load(targets_file.read_text(encoding="utf-8"))
    assert {group["targets"][0] for group in saved} == {
        f"host-{index}:9000" for index in range(8)
    }


@pytest.mark.parametrize("job_name", ["", "   ", None])
def test_register_should_reject_empty_job_name(tmp_path, job_name: str | None) -> None:
    store = prometheus_module.PrometheusTargetStore(tmp_path / "prometheus.yml", 9090)

    with pytest.raises(ValueError, match="job_name must be a non-empty string"):
        store.register(
            cast(Any, job_name),
            [prometheus_module.PrometheusTarget("host-a:9000")],
        )

    assert not (tmp_path / "prometheus-targets.yml").exists()


def test_register_should_preserve_targets_when_job_name_is_empty(tmp_path) -> None:
    targets_file = tmp_path / "prometheus-targets.yml"
    original = "- targets: [existing:9000]\n  labels: {rl_insight_job: trainers}\n"
    targets_file.write_text(original, encoding="utf-8")
    store = prometheus_module.PrometheusTargetStore(tmp_path / "prometheus.yml", 9090)

    with pytest.raises(ValueError, match="job_name must be a non-empty string"):
        store.register("", [prometheus_module.PrometheusTarget("host-a:9000")])

    assert targets_file.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "context", [None, RunContext("override", "alternate", "http://other:18080")]
)
def test_update_prometheus_config_should_submit_normalized_targets_to_ray_hub(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    context: RunContext | None,
) -> None:
    import ray

    from rl_insight.client.ray import client as ray_monitor_client

    implementation = cast(
        Any, ray_monitor_client.MonitorHubActor
    ).__ray_metadata__.modified_class
    hub = implementation()
    hub._initialized = True
    hub._context = RunContext("p", "e", "http://server:18080", initialized=True)
    actor = MagicMock()
    actor.get_context.remote.return_value = hub._context
    actor.submit_targets.remote.side_effect = hub.submit_targets
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "get", lambda ref, *, timeout: ref)
    monkeypatch.setattr(ray_monitor_client, "get_or_create_monitor_hub", lambda: actor)
    monkeypatch.setattr(
        ray_monitor_client, "initialize_hub_connection", lambda *a, **kw: None
    )
    response = MagicMock()
    post = MagicMock(return_value=response)
    monkeypatch.setenv("RL_INSIGHT_SERVER_URL", "http://server:18080/")
    monkeypatch.setattr(prometheus_module.requests, "post", post)

    try:
        prometheus_module.update_prometheus_config(
            ["host-a:9000", "host-b:9000"],
            job_name="workers",
            labels=[{"rank": 0}, None],
            context=context,
        )
    finally:
        api.finish()

    actor.submit_targets.remote.assert_called_once_with(
        ["host-a:9000", "host-b:9000"],
        "workers",
        [{"rank": 0}, None],
        context=context,
    )
    actor.get_context.remote.assert_not_called()
    expected = context or hub._context
    post.assert_called_once_with(
        f"{expected.server_url}/api/v1/prometheus/targets",
        json={
            "job_name": "workers",
            "targets": [
                {
                    "target": "host-a:9000",
                    "labels": {"rank": "0", **expected.labels()},
                },
                {
                    "target": "host-b:9000",
                    "labels": expected.labels(),
                },
            ],
        },
        timeout=10,
    )
    response.raise_for_status.assert_called_once_with()
    assert "Registered 2 Prometheus targets" in capsys.readouterr().out


def test_update_prometheus_config_should_reject_mismatched_labels_when_lengths_differ() -> (
    None
):
    with pytest.raises(ValueError, match="labels length must match"):
        prometheus_module.update_prometheus_config(
            ["host-a:9000", "host-b:9000"], labels=[{"rank": 0}]
        )


def test_hub_targets_keep_registration_failures_for_explicit_retry(
    monkeypatch,
    caplog,
):
    from rl_insight.collector.ray_monitor_hub import MonitorHubActor

    context = RunContext.create("p", "e", "http://server")
    implementation = cast(Any, MonitorHubActor).__ray_metadata__.modified_class
    hub = implementation.__new__(implementation)
    hub.__init__()
    hub._initialized = True
    hub._context = context
    override = RunContext("override", "alternate", "http://other")
    addresses = ["host:9000"]
    item = (addresses, "workers", None, override, False)
    response = MagicMock()
    response.raise_for_status.side_effect = prometheus_module.requests.HTTPError(
        "identity conflict"
    )
    post = MagicMock(return_value=response)
    monkeypatch.setattr(prometheus_module.requests, "post", post)
    hub.submit_targets(addresses, "workers", context=override)
    assert "identity conflict" in caplog.text
    assert hub._pending_targets == [item]
    hub.init(OmegaConf.create({}))
    post.assert_called_once()
    post.side_effect = prometheus_module.requests.ConnectionError("offline")
    hub.flush_pending_targets()
    assert "offline" in caplog.text
    assert hub._pending_targets == [item]
    post.side_effect = None
    response.raise_for_status.side_effect = [
        prometheus_module.requests.HTTPError("identity conflict"),
        None,
    ]
    hub.submit_targets(["other:9000"], "workers")
    assert hub._pending_targets == [item]
    assert post.call_args.args == ("http://server/api/v1/prometheus/targets",)
    response.raise_for_status.side_effect = None
    hub.flush_pending_targets()
    assert not hub._pending_targets
    assert post.call_args.args == ("http://other/api/v1/prometheus/targets",)
