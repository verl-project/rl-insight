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

"""Load and merge RL-Insight monitor configuration."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from omegaconf import DictConfig, OmegaConf

from .constants import (
    MonitorBackend,
    MonitorDefaults,
    MonitorEnv,
    MonitorHardware,
    MonitorPaths,
)

logger = logging.getLogger(__name__)


_TRAINING_MONITOR_DEFAULTS = OmegaConf.create(
    {
        "server": {
            "namespace": MonitorDefaults.NAMESPACE,
            "backend": MonitorBackend.RAY,
            "url": "",
        },
        "prometheus": {
            "metrics_report_port": MonitorDefaults.METRICS_REPORT_PORT,
        },
        "hardware": {
            "enable": MonitorHardware.ENABLED,
            "interval_seconds": MonitorHardware.INTERVAL_SECONDS,
            "collectors": list(MonitorHardware.COLLECTORS),
        },
    }
)
__all__ = [
    "RuntimeConfigError",
    "deserialize_runtime_config",
    "load_monitor_config",
    "load_server_config_file",
    "runtime_config_env",
    "runtime_config_from_env",
    "serialize_runtime_config",
]


def _runtime_config_module():
    from .runtime_config import (
        RuntimeConfigError,
        deserialize_runtime_config,
        digest_runtime_config,
        runtime_config_env,
        runtime_config_from_env,
        serialize_runtime_config,
    )

    return {
        "RuntimeConfigError": RuntimeConfigError,
        "deserialize_runtime_config": deserialize_runtime_config,
        "digest_runtime_config": digest_runtime_config,
        "runtime_config_env": runtime_config_env,
        "runtime_config_from_env": runtime_config_from_env,
        "serialize_runtime_config": serialize_runtime_config,
    }


def __getattr__(name: str):
    exported = _runtime_config_module()
    if name in exported:
        return exported[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# External training outputs use a narrow, stable interface. Keep this mapping
# local to the loader so managed Ray and hardware behavior remain unchanged.
_EXTERNAL_SINKS = {
    "prometheus": "rl_insight.client.push.sinks.prometheus:create_sink",
    "otlp": "rl_insight.client.push.sinks.otlp:create_sink",
}
_EXTERNAL_KEYS = {"metrics", "traces"}


def _external_url(value: Any, field: str) -> str:
    """Validate the HTTP trace endpoint before creating an exporter."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} requires a valid HTTP(S) URL")
    raw = value.strip()
    parsed = urlparse(raw)
    try:
        port_ok = parsed.port is None or 1 <= parsed.port <= 65535
    except ValueError:
        port_ok = False
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.fragment
        or any(c.isspace() for c in raw)
        or not port_ok
    ):
        raise ValueError(f"{field} requires a valid HTTP(S) URL")
    return raw.rstrip("/")


def _external_headers(value: Any, field: str) -> dict[str, str]:
    """Keep HTTP headers scalar, as required by the OTLP exporter."""
    if value is None:
        return {}
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str)
        or not isinstance(item, (str, int, float, bool))
        or any(c in key + str(item) for c in "\r\n")
        for key, item in value.items()
    ):
        raise ValueError(f"{field} must contain scalar HTTP header values")
    return {key: str(item) for key, item in value.items()}


def _copy_defaults() -> DictConfig:
    """Return a fresh copy of the built-in training defaults."""
    return OmegaConf.create(
        OmegaConf.to_container(_TRAINING_MONITOR_DEFAULTS, resolve=True)
    )


def _merge_external_config(base: DictConfig) -> DictConfig:
    """Merge the YAML file pointed to by ``RL_INSIGHT_CONFIG`` (if any) onto ``base``.

    A missing/unreadable file only logs a warning; monitoring must never crash
    training because of a bad config path.
    """
    raw_path = os.environ.get(MonitorEnv.CONFIG_PATH, "").strip()
    if not raw_path:
        return base
    path = Path(raw_path).expanduser()
    if not path.is_file():
        logger.warning(
            "[rl-insight] %s points to %s, but no such file exists; ignoring.",
            MonitorEnv.CONFIG_PATH,
            path,
        )
        return base
    try:
        external = OmegaConf.load(str(path))
    except Exception as exc:  # noqa: BLE001 - config errors must not break training
        logger.warning(
            "[rl-insight] Failed to load %s (%s); ignoring external config.",
            path,
            exc,
        )
        return base
    return OmegaConf.merge(base, external)


def _merge_push_sinks(base: DictConfig, override: DictConfig) -> DictConfig:
    """Merge union sinks by name so a partial training output cannot hide Tempo."""
    base_sinks = OmegaConf.select(base, "push.sinks") or []
    override_sinks = OmegaConf.select(override, "push.sinks") or []
    base_by_name = {str(OmegaConf.select(item, "name")): item for item in base_sinks}
    for item in override_sinks:
        name = str(OmegaConf.select(item, "name"))
        if name in base_by_name:
            base_by_name[name] = OmegaConf.merge(base_by_name[name], item)
        else:
            base_by_name[name] = item
    merged = OmegaConf.merge(base, override)
    OmegaConf.update(merged, "push.sinks", list(base_by_name.values()), force_add=True)
    return merged


def _external_outputs(config: Mapping[str, Any] | DictConfig | None) -> DictConfig | None:
    """Translate ``trainer.rl_insight`` metrics and traces into Push sinks."""
    if config is None:
        return None
    source = config if OmegaConf.is_config(config) else OmegaConf.create(dict(config))
    node = OmegaConf.select(source, "rl_insight")
    if node is None:
        trainers = OmegaConf.select(source, "trainer")
        if trainers is not None and _EXTERNAL_KEYS.intersection(trainers.keys()):
            node = trainers
    if node is not None and not isinstance(node, DictConfig):
        return None
    trainer_node = OmegaConf.select(source, "trainer.rl_insight")
    if isinstance(trainer_node, DictConfig):
        node = trainer_node
    root_metrics = OmegaConf.select(source, "metrics")
    root_traces = OmegaConf.select(source, "traces")
    if root_metrics is not None or root_traces is not None:
        node = source
    if node is None or not _EXTERNAL_KEYS.intersection(node.keys()):
        return None
    if OmegaConf.select(node, "enabled", default=True) is False:
        return None

    sinks: list[dict[str, Any]] = []
    metrics = OmegaConf.select(node, "metrics") or {}
    traces = OmegaConf.select(node, "traces") or {}
    if metrics:
        if metrics.get("pull") is not True:
            raise ValueError("metrics.pull must be true for external training metrics")
        port = metrics.get("port")
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("metrics.port must be an integer from 0 to 65535")
        sinks.append(
            {
                "name": "prometheus",
                "driver": _EXTERNAL_SINKS["prometheus"],
                "port": port,
                "streams": ["metric"],
                "streams_from_rollout": True,
            }
        )
    if traces:
        endpoint = _external_url(traces.get("endpoint"), "traces.endpoint")
        headers = _external_headers(traces.get("headers"), "traces.headers")
        sinks.append(
            {
                "name": "tempo",
                "driver": _EXTERNAL_SINKS["otlp"],
                "endpoint": endpoint,
                "headers": headers,
                "platform": str(traces.get("platform") or ""),
                "streams": ["trace"],
            }
        )
    return OmegaConf.merge(
        _copy_defaults(),
        {
            "server": {
                "backend": MonitorBackend.PUSH,
                "url": "",
                "enable": False,
                "port": 0,
            },
            "prometheus": {"metrics_report_port": 0},
            "push": {"sinks": sinks},
        },
    )


def load_monitor_config(
    config: Mapping[str, Any] | DictConfig | None = None,
) -> DictConfig:
    """Load monitor config with layered overrides.

    Precedence (lowest to highest): built-in defaults, the external YAML named
    by ``RL_INSIGHT_CONFIG``, the explicit ``config`` argument (``init(config)``),
    and finally the ``RL_INSIGHT_SERVER_URL`` / ``RL_INSIGHT_SERVER_BACKEND``
    environment variables.

    Args:
        config: Partial mapping or ``DictConfig`` merged on top of defaults and
            external file config; may be ``None``.

    Returns:
        Fully merged config with environment variable overrides applied.
    """
    from .runtime_config import runtime_config_from_env

    external = _external_outputs(config)
    runtime_path = Path(
        os.environ.get(MonitorEnv.CONFIG_PATH, "").strip()
    ).expanduser()
    if external is not None:
        # Training outputs are usually only a subset (for example metrics
        # without Tempo). Keep the deployment YAML's complete sink list as the
        # base, then overlay the training endpoints selected for this run.
        if not runtime_path.is_file():
            return external
        deployment = _merge_external_config(_copy_defaults())
        if str(deployment.server.backend).strip() != MonitorBackend.PUSH:
            return external
        merged = _merge_push_sinks(external, deployment)
    else:
        runtime = runtime_config_from_env()
        merged = _copy_defaults()
        if runtime is not None:
            merged = OmegaConf.merge(merged, runtime)
        else:
            merged = _merge_external_config(merged)

    if config is not None:
        user = (
            OmegaConf.create(OmegaConf.to_container(config, resolve=True))
            if OmegaConf.is_config(config)
            else OmegaConf.create(dict(config))
        )
        merged = OmegaConf.merge(merged, user)

    if url := os.environ.get(MonitorEnv.SERVER_URL):
        merged.server.url = str(url).strip()
    if backend := os.environ.get(MonitorEnv.SERVER_BACKEND, "").strip():
        merged.server.backend = backend
    return merged


def load_server_config_file(config_path: str | Path | None = None) -> DictConfig:
    """Load server YAML used by ``rl-insight server start/stop``.

    Args:
        config_path: YAML file path; default is the bundled ``config/config.yaml``.

    Returns:
        Loaded server config.
    """
    yaml_path = (
        MonitorPaths.CONFIG_FILE.resolve()
        if config_path is None
        else Path(config_path).expanduser().resolve()
    )
    if config_path is None:
        user_conf = OmegaConf.load(str(yaml_path))
    else:
        default_conf = OmegaConf.load(str(MonitorPaths.CONFIG_FILE.resolve()))
        user_conf = OmegaConf.merge(default_conf, OmegaConf.load(str(yaml_path)))
    conf = OmegaConf.merge(
        OmegaConf.create({"service_root": str(yaml_path.parent)}),
        user_conf,
    )
    conf = OmegaConf.create(OmegaConf.to_container(conf, resolve=True))
    del conf.service_root
    return conf
