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

"""Unit tests for RL-Insight server command handlers."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest
import requests
from omegaconf import OmegaConf

from rl_insight import cli
from rl_insight.server import commands as commands_module
from rl_insight.utils.prometheus_utils import PrometheusTarget


def test_parser_should_accept_targets_add_command(tmp_path) -> None:
    target_file = tmp_path / "targets.yaml"

    args = cli._build_parser().parse_args(
        ["server", "targets", "add", str(target_file)]
    )

    assert args.target_file == target_file
    assert args.func.__name__ == "add_targets"


@pytest.mark.parametrize("flags", [[], ["--auto-port", "--detach"]])
def test_parser_should_accept_log_dir_for_server_start(tmp_path, flags) -> None:
    log_dir = tmp_path / "rl-insight-data"

    args = cli._build_parser().parse_args(
        ["server", "start", "--log-dir", str(log_dir), *flags]
    )

    assert args.log_dir == log_dir
    assert args.detach == bool(flags)
    assert args.auto_port == bool(flags)
    assert args.func.__name__ == "start"


def test_parser_should_accept_relative_extra_dashboard_dir() -> None:
    args = cli._build_parser().parse_args(
        ["server", "start", "--extra-dashboard-dir", "relative/dashboards"]
    )

    assert args.extra_dashboard_dir == Path("relative/dashboards")


def test_apply_log_dir_should_override_server_data_dir(tmp_path) -> None:
    conf = OmegaConf.create({"server": {"data_dir": None}})

    commands_module.ServerCommands._apply_log_dir(conf, tmp_path / "logs")

    assert conf.server.data_dir == str(tmp_path / "logs")


def test_data_dir_should_resolve_explicit_and_default_paths(tmp_path) -> None:
    explicit = OmegaConf.create({"server": {"data_dir": str(tmp_path / "logs")}})
    default = OmegaConf.create({"server": {}})

    assert commands_module.ServerCommands._data_dir(explicit) == tmp_path / "logs"
    assert commands_module.ServerCommands._data_dir(default) == (
        commands_module.DEFAULT_STATE_ROOT / "data"
    )


def test_add_targets_should_register_each_job_and_reload_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    target_file = tmp_path / "targets.yaml"
    target_file.write_text(
        """
jobs:
  - job_name: npu-exporter
    targets:
      - target: node-a:8082
        labels:
          node: node-a
  - job_name: node-exporter
    targets:
      - node-a:9100
""".strip(),
        encoding="utf-8",
    )
    runtime_config = OmegaConf.create({"prometheus": {"prometheus_port": 54321}})
    OmegaConf.save(runtime_config, tmp_path / "server.yaml")
    monkeypatch.setattr(
        commands_module.ServerServiceManager,
        "active_state",
        lambda self: {"runtime_dir": str(tmp_path)},
    )
    store = MagicMock()
    factory = MagicMock(return_value=store)
    monkeypatch.setattr(
        commands_module.PrometheusTargetStore,
        "from_config",
        factory,
    )

    result = commands_module.ServerCommands().add_targets(
        argparse.Namespace(target_file=target_file, config=None)
    )

    assert result == 0
    actual = factory.call_args.args[0]
    assert actual.prometheus.prometheus_port == 54321
    assert store.register.call_args_list == [
        call(
            "npu-exporter",
            [PrometheusTarget("node-a:8082", {"node": "node-a"})],
        ),
        call(
            "node-exporter",
            [PrometheusTarget("node-a:9100")],
        ),
    ]
    store.reload.assert_called_once_with()


def test_add_targets_should_reject_empty_jobs_before_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    target_file = tmp_path / "targets.yaml"
    target_file.write_text("jobs: []\n", encoding="utf-8")
    store_factory = MagicMock()
    monkeypatch.setattr(
        commands_module.PrometheusTargetStore, "from_config", store_factory
    )

    result = commands_module.ServerCommands().add_targets(
        argparse.Namespace(target_file=target_file, config=None)
    )

    assert result == 2
    store_factory.assert_not_called()
    assert "jobs must be a non-empty list" in capsys.readouterr().err


def test_add_targets_should_reject_missing_job_name_before_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    target_file = tmp_path / "targets.yaml"
    target_file.write_text("jobs:\n  - targets: [node-a:9100]\n", encoding="utf-8")
    store_factory = MagicMock()
    monkeypatch.setattr(
        commands_module.PrometheusTargetStore, "from_config", store_factory
    )

    result = commands_module.ServerCommands().add_targets(
        argparse.Namespace(target_file=target_file, config=None)
    )

    assert result == 2
    store_factory.assert_not_called()
    assert "job_name must be a non-empty string" in capsys.readouterr().err


def test_add_targets_should_fail_when_reload_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    target_file = tmp_path / "targets.yaml"
    target_file.write_text(
        "jobs:\n  - job_name: node-exporter\n    targets: [node-a:9100]\n",
        encoding="utf-8",
    )
    store = MagicMock()
    store.reload.side_effect = requests.ConnectionError("connection refused")
    monkeypatch.setattr(
        commands_module.PrometheusTargetStore,
        "from_config",
        MagicMock(return_value=store),
    )

    result = commands_module.ServerCommands().add_targets(
        argparse.Namespace(target_file=target_file, config=None)
    )

    assert result == 1
    assert "Failed to add Prometheus targets" in capsys.readouterr().err
