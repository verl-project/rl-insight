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

"""Unit tests for rendering local server runtime files."""

from __future__ import annotations

import os
import socket
from contextlib import ExitStack

import pytest
import yaml
from omegaconf import OmegaConf

from rl_insight.server import runtime as runtime_module
from rl_insight.utils.monitor_config_loader import load_server_config_file

_render_prometheus_config = runtime_module._render_prometheus_config


def _targets_file(tmp_path):
    return tmp_path / "data" / "targets" / "prometheus-targets.yml"


def _prometheus_conf(source, tmp_path):
    return OmegaConf.create(
        {
            "server": {"data_dir": str(tmp_path / "data")},
            "prometheus": {"config_file": str(source)},
        }
    )


def test_render_prometheus_config_should_reference_and_preserve_file_sd_targets(
    tmp_path,
) -> None:
    source = tmp_path / "source-prometheus.yml"
    source.write_text(
        yaml.safe_dump(
            {
                "global": {"scrape_interval": "10s"},
                "scrape_configs": [],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    targets_file = _targets_file(tmp_path)
    targets_file.parent.mkdir(parents=True)
    existing_targets = [
        {
            "targets": ["node-a:9100"],
            "labels": {"rl_insight_job": "node-exporter"},
        }
    ]
    targets_file.write_text(yaml.safe_dump(existing_targets), encoding="utf-8")
    conf = _prometheus_conf(source, tmp_path)

    rendered_path = _render_prometheus_config(conf, runtime_dir)
    rendered = yaml.safe_load(rendered_path.read_text(encoding="utf-8"))

    assert yaml.safe_load(targets_file.read_text(encoding="utf-8")) == existing_targets
    assert rendered["scrape_configs"] == [
        {
            "job_name": "rl-insight-dynamic",
            "file_sd_configs": [
                {
                    "files": [str(targets_file.resolve())],
                    "refresh_interval": "5s",
                }
            ],
            "relabel_configs": [
                {
                    "source_labels": ["rl_insight_job"],
                    "target_label": "job",
                },
                {"regex": "rl_insight_job", "action": "labeldrop"},
            ],
        }
    ]


def test_render_prometheus_config_should_migrate_existing_static_targets(
    tmp_path,
) -> None:
    source = tmp_path / "source-prometheus.yml"
    source.write_text(
        yaml.safe_dump({"global": {"scrape_interval": "10s"}, "scrape_configs": []}),
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    runtime_config = runtime_dir / "prometheus.yml"
    runtime_config.write_text(
        yaml.safe_dump(
            {
                "scrape_configs": [
                    {
                        "job_name": "node-exporter",
                        "static_configs": [
                            {
                                "targets": ["node-a:9100"],
                                "labels": {"node": "node-a"},
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    conf = _prometheus_conf(source, tmp_path)

    _render_prometheus_config(conf, runtime_dir)

    targets_file = _targets_file(tmp_path)
    assert yaml.safe_load(targets_file.read_text(encoding="utf-8")) == [
        {
            "targets": ["node-a:9100"],
            "labels": {
                "rl_insight_job": "node-exporter",
                "node": "node-a",
            },
        }
    ]


def test_render_prometheus_config_should_move_legacy_runtime_targets_to_data(
    tmp_path,
) -> None:
    source = tmp_path / "source-prometheus.yml"
    source.write_text("scrape_configs: []\n", encoding="utf-8")
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    legacy_targets = [
        {
            "targets": ["trainer:9092"],
            "labels": {"rl_insight_job": "trainer_metrics"},
        }
    ]
    (runtime_dir / "prometheus-targets.yml").write_text(
        yaml.safe_dump(legacy_targets), encoding="utf-8"
    )

    _render_prometheus_config(_prometheus_conf(source, tmp_path), runtime_dir)

    assert (
        yaml.safe_load(_targets_file(tmp_path).read_text(encoding="utf-8"))
        == legacy_targets
    )


def test_render_prometheus_config_should_migrate_only_runtime_added_targets(
    tmp_path,
) -> None:
    source = tmp_path / "source-prometheus.yml"
    source_job = {
        "job_name": "node-exporter",
        "metrics_path": "/custom-metrics",
        "static_configs": [{"targets": ["node-a:9100"]}],
    }
    source.write_text(
        yaml.safe_dump({"scrape_configs": [source_job]}, sort_keys=False),
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    (runtime_dir / "prometheus.yml").write_text(
        yaml.safe_dump(
            {
                "scrape_configs": [
                    {
                        **source_job,
                        "static_configs": [{"targets": ["node-a:9100", "node-b:9100"]}],
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    conf = _prometheus_conf(source, tmp_path)

    rendered_path = _render_prometheus_config(conf, runtime_dir)

    rendered = yaml.safe_load(rendered_path.read_text(encoding="utf-8"))
    assert rendered["scrape_configs"][0] == source_job
    profile_job = rendered["scrape_configs"][1]
    assert profile_job["metrics_path"] == "/custom-metrics"
    assert profile_job["file_sd_configs"] == [
        {
            "files": [str(_targets_file(tmp_path).resolve())],
            "refresh_interval": "5s",
        }
    ]
    assert profile_job["relabel_configs"][:3] == [
        {
            "source_labels": ["rl_insight_job"],
            "regex": "node\\-exporter",
            "action": "keep",
        },
        {"source_labels": ["rl_insight_job"], "target_label": "job"},
        {"regex": "rl_insight_job", "action": "labeldrop"},
    ]
    assert yaml.safe_load(_targets_file(tmp_path).read_text(encoding="utf-8")) == [
        {
            "targets": ["node-b:9100"],
            "labels": {"rl_insight_job": "node-exporter"},
        }
    ]


def test_render_prometheus_config_should_preserve_colliding_custom_job(
    tmp_path,
) -> None:
    source = tmp_path / "source-prometheus.yml"
    custom_job = {
        "job_name": "rl-insight-dynamic",
        "static_configs": [{"targets": ["custom:9090"]}],
    }
    source.write_text(
        yaml.safe_dump({"scrape_configs": [custom_job]}, sort_keys=False),
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    conf = _prometheus_conf(source, tmp_path)

    rendered_path = _render_prometheus_config(conf, runtime_dir)

    jobs = yaml.safe_load(rendered_path.read_text(encoding="utf-8"))["scrape_configs"]
    assert jobs[0] == custom_job
    assert [job["job_name"] for job in jobs] == [
        "rl-insight-dynamic",
        "rl-insight-dynamic-1",
        "rl-insight-dynamic-2",
    ]


def test_render_prometheus_config_should_migrate_targets_from_colliding_job(
    tmp_path,
) -> None:
    source = tmp_path / "source-prometheus.yml"
    source_job = {
        "job_name": "rl-insight-dynamic",
        "static_configs": [{"targets": ["node-a:9100"]}],
    }
    source.write_text(
        yaml.safe_dump({"scrape_configs": [source_job]}, sort_keys=False),
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    (runtime_dir / "prometheus.yml").write_text(
        yaml.safe_dump(
            {
                "scrape_configs": [
                    {
                        **source_job,
                        "static_configs": [{"targets": ["node-a:9100", "node-b:9100"]}],
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    conf = _prometheus_conf(source, tmp_path)

    _render_prometheus_config(conf, runtime_dir)

    assert yaml.safe_load(_targets_file(tmp_path).read_text(encoding="utf-8")) == [
        {
            "targets": ["node-b:9100"],
            "labels": {"rl_insight_job": "rl-insight-dynamic"},
        }
    ]


def test_render_prometheus_config_should_not_leave_partial_targets_on_write_failure(
    monkeypatch, tmp_path
) -> None:
    source = tmp_path / "source-prometheus.yml"
    source.write_text("scrape_configs: []\n", encoding="utf-8")
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    targets_file = _targets_file(tmp_path)
    real_replace = os.replace

    def fail_targets_replace(source_path, target_path) -> None:
        if target_path == targets_file.resolve():
            raise OSError("simulated interrupted migration")
        real_replace(source_path, target_path)

    monkeypatch.setattr(runtime_module.os, "replace", fail_targets_replace)
    conf = _prometheus_conf(source, tmp_path)

    with pytest.raises(OSError, match="simulated interrupted migration"):
        _render_prometheus_config(conf, runtime_dir)

    assert not targets_file.exists()


@pytest.mark.parametrize("udp", [False, True])
def test_auto_ports_and_rendered_config(tmp_path, udp):
    conf = load_server_config_file()
    keys = [
        "server.port",
        "prometheus.prometheus_port",
        "grafana.port",
        "tempo.query_port",
        "otel.otel_port",
        "tempo.grpc_port",
        "tempo.memberlist_port",
    ]
    with ExitStack() as sockets:
        occupied = sockets.enter_context(
            socket.socket(type=socket.SOCK_DGRAM if udp else socket.SOCK_STREAM)
        )
        occupied.bind(("0.0.0.0", 0))
        port = occupied.getsockname()[1]
        for key in keys:
            OmegaConf.update(conf, key, port)
        runtime_module.LocalServiceRuntime(conf, tmp_path)._assign_ports()
        assigned = [OmegaConf.select(conf, key) for key in keys]
        assert len(set(assigned)) == 7
        assert conf.tempo.memberlist_port != port
        if not udp:
            assert port not in assigned
        for value in assigned:
            sockets.enter_context(socket.socket()).bind(("0.0.0.0", value))
        rendered = runtime_module._render_tempo_config(
            conf, tmp_path, tmp_path, "2.6.1"
        )
        tempo = yaml.safe_load(rendered.read_text())
        assert tempo["server"]["grpc_listen_port"] == conf.tempo.grpc_port
        assert tempo["memberlist"]["bind_port"] == conf.tempo.memberlist_port
        assert "stream_over_http_enabled" not in tempo


def test_rendered_tempo_config_should_use_retention_for_search_max_duration(
    tmp_path,
):
    conf = load_server_config_file()

    rendered = runtime_module._render_tempo_config(conf, tmp_path, tmp_path, "2.6.1")
    tempo = yaml.safe_load(rendered.read_text(encoding="utf-8"))

    assert tempo["query_frontend"]["search"]["max_duration"] == "720h"


@pytest.mark.parametrize("races", [0, 1, 3])
def test_auto_port_real_start_retry_and_cleanup(tmp_path, monkeypatch, races):
    conf = load_server_config_file()
    for name in ("prometheus", "tempo", "grafana"):
        conf[name].enable = False
    conf.server.runtime_dir = str(tmp_path / "runtime")
    conf.server.state_file = str(tmp_path / "state.json")
    conf.server.data_dir = str(tmp_path / "data")
    runtime = runtime_module.LocalServiceRuntime(conf, tmp_path)
    spawn_service = runtime_module._spawn_service
    processes = []
    with ExitStack() as sockets:
        occupied = sockets.enter_context(socket.socket())
        occupied.bind(("0.0.0.0", 0))
        occupied.listen()
        conf.server.port = occupied.getsockname()[1]

        def spawn(name, command, log_file):
            if len(processes) < races:
                blocker = sockets.enter_context(socket.socket())
                blocker.bind(("0.0.0.0", conf.server.port))
                blocker.listen()
            process = spawn_service(name, command, log_file)
            processes.append(process)
            return process

        monkeypatch.setattr(runtime_module, "_spawn_service", spawn)
        try:
            if races == 3:
                with pytest.raises(runtime_module.PortConflictError):
                    runtime.start(detach=True, attach_logs=False, auto_port=True)
            else:
                runtime.start(detach=True, attach_logs=False, auto_port=True)
                assert conf.server.port != occupied.getsockname()[1]
                assert (
                    OmegaConf.load(tmp_path / "runtime/server.yaml").server.port
                    == conf.server.port
                )
                assert runtime.stop()[0] == 0
            assert len(processes) == min(races + 1, 3)
            for process in processes:
                process.wait(timeout=5)
            assert not runtime.state_file.exists()
        finally:
            for process in processes:
                runtime_module._terminate_process(process)


def test_provisioning_uses_direct_sources_and_execution_filters(tmp_path):
    import json

    conf = load_server_config_file()
    conf.server.runtime_dir = str(tmp_path / "runtime")
    conf.server.data_dir = str(tmp_path / "data")
    runtime = runtime_module.LocalServiceRuntime(conf, tmp_path / "install")
    files = runtime.prepare_files()
    provisioning = files.grafana_config.parent / "provisioning/datasources/default.yml"
    sources = yaml.safe_load(provisioning.read_text())["datasources"]
    assert {s["uid"] for s in sources} == {"prometheus", "tempo"}
    assert all("/api/v1/" not in s["url"] for s in sources)
    dashboards = list((files.grafana_config.parent / "dashboards").rglob("*.json"))
    assert len(dashboards) >= 5
    for path in dashboards:
        dashboard = json.loads(path.read_text())
        assert "run_id" not in json.dumps(dashboard)
        for element in dashboard["spec"]["elements"].values():
            panel = element.get("spec", {})
            if panel.get("title") in {"state timeline", "state_timeline"}:
                query = panel["data"]["spec"]["queries"][0]["spec"]["query"]["spec"][
                    "query"
                ]
                assert '"state_interval"' in query and "span.experiment_name" in query
                partition = next(
                    t
                    for t in panel["data"]["spec"]["transformations"]
                    if t["group"] == "partitionByValues"
                )
                assert "experiment_name" in partition["spec"]["options"]["fields"]


def test_mcp_opt_in_and_missing_dependency(tmp_path, monkeypatch, capsys):
    conf = load_server_config_file()
    monkeypatch.setattr(runtime_module, "find_spec", lambda name: None)
    assert runtime_module._start_mcp(conf, tmp_path) is None
    assert not capsys.readouterr().err
    conf.mcp.enable = True
    assert runtime_module._start_mcp(conf, tmp_path) is None
    assert "rl-insight[mcp]" in capsys.readouterr().err


def test_managed_mcp_ports_status_ownership_and_stop(tmp_path, capsys):
    pytest.importorskip("mcp")
    from rl_insight.cli import main

    conf = load_server_config_file()
    conf.server.state_file = str(tmp_path / "state.json")
    conf.mcp.enable = True
    conf.prometheus.prometheus_port = conf.tempo.query_port = 0
    runtime = runtime_module.LocalServiceRuntime(conf, tmp_path)
    runtime._assign_ports()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        conf.mcp.port = sock.getsockname()[1]
    service = runtime_module._start_mcp(conf, tmp_path)
    assert service is not None
    try:
        assert service.command[-4:] == [
            "--prom-url",
            f"http://127.0.0.1:{conf.prometheus.prometheus_port}",
            "--tempo-url",
            f"http://127.0.0.1:{conf.tempo.query_port}",
        ]
        stack = runtime_module.StartedStack([service], runtime.state_file, tmp_path)
        runtime_module._write_state(stack, conf)
        config = tmp_path / "config.yaml"
        conf.server.data_dir = str(tmp_path / "configured")
        (tmp_path / "configured").mkdir()
        OmegaConf.save(conf, config)
        assert main(["server", "status", "--config", str(config)]) == 0
        assert f"127.0.0.1:{conf.mcp.port}/mcp" in capsys.readouterr().out
        (tmp_path / "configured").rmdir()
        assert main(["server", "status", "--config", str(config)]) == 1
        assert str(tmp_path / "configured") in capsys.readouterr().err
        assert (
            main(
                [
                    "server",
                    "status",
                    "--config",
                    str(config),
                    "--log-dir",
                    str(tmp_path),
                ]
            )
            == 0
        )
        assert f"127.0.0.1:{conf.mcp.port}/mcp" in capsys.readouterr().out
        # A second launch on an occupied port cannot adopt or stop the listener.
        assert runtime_module._start_mcp(conf, tmp_path) is None
        assert "Monitoring continues" in capsys.readouterr().err
        service.created_at -= 1
        runtime_module._write_state(stack, conf)
        assert "skipped" in runtime.stop()[1][0]["status"]
        assert service.process.poll() is None
        service.created_at = runtime_module.psutil.Process(
            service.process.pid
        ).create_time()
        runtime_module._write_state(stack, conf)
        assert runtime.stop()[1][0]["status"] == "stopped"
        assert service.process.wait(timeout=5) is not None
    finally:
        runtime_module._terminate_process(service.process)


def test_optional_exit_does_not_stop_monitoring(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    monitor = runtime_module.StartedService(
        "prometheus", Mock(), [], tmp_path / "prom.log"
    )
    monitor.process.poll.return_value = None
    mcp = runtime_module.StartedService("mcp", Mock(), [], tmp_path / "mcp.log")
    mcp.process.poll.return_value = 1
    stack = runtime_module.StartedStack(
        [monitor, mcp], tmp_path / "state.json", tmp_path
    )

    def interrupt(_):
        assert stack.services == [monitor]
        raise KeyboardInterrupt

    stopped = []
    monkeypatch.setattr(runtime_module.time, "sleep", interrupt)
    monkeypatch.setattr(runtime_module, "stop_started_services", stopped.extend)
    assert runtime_module.LocalServiceRuntime.wait(stack, attach_logs=False) == 130
    assert stopped == [monitor]
    assert "Monitoring continues" in capsys.readouterr().err


def test_managed_mcp_spawn_failure_keeps_server_running(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    conf = load_server_config_file()
    conf.server.state_file = str(tmp_path / "state.json")
    conf.mcp.enable = True
    deps = Mock()
    deps.check.return_value = deps.missing.return_value = (
        deps.enabled_services.return_value
    ) = []
    runtime = runtime_module.LocalServiceRuntime(conf, tmp_path, deps)
    monkeypatch.setattr(
        runtime, "prepare_files", Mock(return_value=Mock(server_config="server.yaml"))
    )
    monkeypatch.setattr(runtime_module, "find_spec", lambda name: True)
    monitor = Mock(pid=12345)
    monitor.poll.return_value = None
    spawn = Mock(side_effect=[monitor, RuntimeError("cannot spawn MCP")])
    monkeypatch.setattr(runtime_module, "_spawn_service", spawn)
    stack = runtime.start(detach=True, attach_logs=False)
    assert [call.args[0] for call in spawn.call_args_list] == [
        "rl-insight-server",
        "mcp",
    ]
    assert [service.process for service in stack.services] == [monitor]
    assert "cannot spawn MCP" in capsys.readouterr().err
    monitor.terminate.assert_not_called()
    assert (
        runtime_module._read_state(runtime.state_file)["services"][0]["pid"]
        == monitor.pid
    )


@pytest.mark.parametrize("outcome", ["killed", "timeout", "identity_changed", "gone"])
def test_mcp_stop_rechecks_identity_and_retains_failed_state(
    tmp_path, monkeypatch, outcome
):
    import json
    from unittest.mock import Mock

    conf = load_server_config_file()
    conf.server.state_file = str(tmp_path / "state.json")
    runtime = runtime_module.LocalServiceRuntime(conf, tmp_path)
    mcp = {
        "name": "mcp",
        "pid": 101,
        "created_at": 42,
        "command": ["python", "-m", "rl_insight.cli", "mcp"],
    }
    state = {"services": [{"name": "tempo", "pid": 102}, mcp], "runtime_dir": "saved"}
    runtime.state_file.write_text(json.dumps(state))
    process = Mock()
    psutil = runtime_module.psutil
    process.wait.side_effect = [
        psutil.TimeoutExpired(8),
        psutil.TimeoutExpired(2) if outcome == "timeout" else 0,
    ]
    if outcome == "gone":
        process.kill.side_effect = psutil.NoSuchProcess(101)
    owned = Mock(
        side_effect=[process, None if outcome == "identity_changed" else process]
    )
    terminate_backend = Mock()
    monkeypatch.setattr(runtime_module, "_owned_mcp", owned)
    monkeypatch.setattr(runtime_module, "is_process_running", lambda pid: True)
    monkeypatch.setattr(runtime_module, "_terminate_pid", terminate_backend)
    code, rows = runtime.stop()
    terminate_backend.assert_called_once_with(102)
    process.terminate.assert_called_once_with()
    assert owned.call_count == 2
    if outcome == "identity_changed":
        process.kill.assert_not_called()
    else:
        process.kill.assert_called_once_with()
    if outcome in ("timeout", "identity_changed"):
        assert code == 1 and rows[-1]["status"] == "stop failed"
        assert runtime_module._read_state(runtime.state_file) == {
            "services": [mcp],
            "runtime_dir": "saved",
        }
    else:
        assert code == 0 and not runtime.state_file.exists()
    if outcome in ("killed", "timeout"):
        process.wait.assert_called_with(timeout=2)
