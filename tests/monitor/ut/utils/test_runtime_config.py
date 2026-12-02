from __future__ import annotations

import json

import pytest
from omegaconf import OmegaConf

import rl_insight
from rl_insight.utils.monitor_config_loader import (
    load_monitor_config,
    runtime_config_env,
    runtime_config_from_env,
    serialize_runtime_config,
)
from rl_insight.utils.runtime_config import RuntimeConfigError, digest_runtime_config


PUSH_CONFIG = {
    "server": {"backend": "push", "url": "", "enable": False, "port": 0},
    "prometheus": {"metrics_report_port": 0},
    "hardware": {"enable": False, "interval_seconds": 10, "collectors": ["host"]},
    "push": {
        "sinks": [
            {
                "name": "tempo",
                "driver": "rl_insight.client.push.sinks.otlp:create_sink",
                "endpoint": "http://tempo:4318/v1/traces",
                "streams": ["trace"],
            }
        ]
    },
}


def _strip_digest(serialized: str) -> dict:
    payload = json.loads(serialized)
    payload.pop("digest")
    return payload


def test_serialize_and_deserialize_round_trip():
    serialized = serialize_runtime_config(PUSH_CONFIG)
    config = rl_insight.deserialize_runtime_config(serialized)
    assert config.server.backend == "push"
    assert config.push.sinks[0].endpoint == "http://tempo:4318/v1/traces"
    assert set(runtime_config_env(serialized)) == {"RL_INSIGHT_RUNTIME_CONFIG"}


def test_worker_loads_runtime_config_without_a_file(monkeypatch):
    monkeypatch.setenv(
        "RL_INSIGHT_RUNTIME_CONFIG", serialize_runtime_config(PUSH_CONFIG)
    )
    monkeypatch.delenv("RL_INSIGHT_CONFIG", raising=False)
    config = load_monitor_config()
    assert config.server.backend == "push"
    assert config.push.sinks[0].name == "tempo"
    assert runtime_config_from_env() is not None


def test_explicit_training_outputs_keep_precedence(monkeypatch):
    monkeypatch.setenv(
        "RL_INSIGHT_RUNTIME_CONFIG", serialize_runtime_config(PUSH_CONFIG)
    )
    output = {"metrics": {"pull": True, "port": 18081}}
    config = load_monitor_config(output)
    assert config.push.sinks[0].name == "prometheus"
    assert config.push.sinks[0].port == 18081


def test_incomplete_output_config_is_not_serialized():
    with pytest.raises(RuntimeConfigError, match="complete monitor config"):
        serialize_runtime_config({"metrics": {"pull": True, "port": 18080}})


def test_incompatible_version_is_rejected():
    payload = _strip_digest(serialize_runtime_config(PUSH_CONFIG))
    payload["version"] = 999
    with pytest.raises(RuntimeConfigError, match="unsupported"):
        rl_insight.deserialize_runtime_config(json.dumps(payload))


def test_changed_config_is_rejected():
    payload = _strip_digest(serialize_runtime_config(PUSH_CONFIG))
    payload["config"]["push"]["sinks"][0]["endpoint"] = "http://other:4318/v1/traces"
    with pytest.raises(RuntimeConfigError, match="digest mismatch"):
        rl_insight.deserialize_runtime_config(json.dumps(payload))


def test_invalid_json_and_unsupported_sections_are_rejected():
    with pytest.raises(RuntimeConfigError, match="valid JSON"):
        rl_insight.deserialize_runtime_config("not-json")
    serialized = serialize_runtime_config(PUSH_CONFIG)
    payload = _strip_digest(serialized)
    payload["config"]["unknown"] = {}
    payload["digest"] = digest_runtime_config(payload["config"])
    with pytest.raises(RuntimeConfigError, match="unsupported keys"):
        rl_insight.deserialize_runtime_config(json.dumps(payload))


def test_api_init_without_arguments_reads_runtime_environment(monkeypatch):
    from rl_insight import api

    monkeypatch.delenv("RL_INSIGHT_CONFIG", raising=False)
    monkeypatch.setenv(
        "RL_INSIGHT_RUNTIME_CONFIG", serialize_runtime_config(PUSH_CONFIG)
    )
    monkeypatch.setenv("RL_INSIGHT_PROJECT_NAME", "project")
    monkeypatch.setenv("RL_INSIGHT_EXPERIMENT_NAME", "experiment")
    monkeypatch.setattr(api, "create_monitor_client", lambda conf: object())
    monkeypatch.setattr(api, "start_hardware_monitor", lambda *args: None)
    api.finish()
    api.init()
    try:
        assert api._STATE.enabled is True
        assert api._STATE.conf.server.backend == "push"
        assert api._STATE.labels == {
            "project": "project",
            "experiment_name": "experiment",
        }
    finally:
        api.finish()
