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

"""Versioned serialization of the monitor config shared with Ray workers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping

from omegaconf import DictConfig, OmegaConf

from .constants import MonitorBackend, MonitorEnv


class RuntimeConfigError(ValueError):
    """The serialized runtime config is malformed or incompatible."""


_RUNTIME_CONFIG_VERSION = 1
_SUPPORTED_KEYS = frozenset({"server", "prometheus", "hardware", "push"})
_OUTPUT_KEYS = frozenset({"metrics", "traces"})


def _container(config: Mapping[str, object] | DictConfig) -> dict[str, object]:
    if OmegaConf.is_config(config):
        return OmegaConf.to_container(config, resolve=True)
    if not isinstance(config, Mapping):
        raise TypeError("monitor config must be a mapping")
    return OmegaConf.to_container(OmegaConf.create(dict(config)), resolve=True)


def _is_complete_monitor_config(config: Mapping[str, object]) -> bool:
    return "server" in config


def digest_runtime_config(config: Mapping[str, object]) -> str:
    """Return the integrity digest used by the runtime config envelope."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def serialize_runtime_config(config: Mapping[str, object] | DictConfig) -> str:
    """Serialize a complete monitor config for propagation to worker processes."""
    value = _container(config)
    # The worker only needs the resolved transport sections. Training output
    # selectors are consumed while building Push sinks and are not executable
    # client configuration.
    for key in _OUTPUT_KEYS:
        value.pop(key, None)
    if not _is_complete_monitor_config(value):
        raise RuntimeConfigError(
            "runtime config requires a complete monitor config; "
            "resolve it with load_monitor_config(config=...) first"
        )
    payload = {
        "version": _RUNTIME_CONFIG_VERSION,
        "digest": digest_runtime_config(value),
        "config": value,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def deserialize_runtime_config(serialized: str) -> DictConfig:
    """Validate and deserialize a worker-safe complete monitor config."""
    raw = serialized.strip() if isinstance(serialized, str) else ""
    if not raw:
        raise RuntimeConfigError(f"{MonitorEnv.RUNTIME_CONFIG} is empty")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeConfigError(f"{MonitorEnv.RUNTIME_CONFIG} is not valid JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise RuntimeConfigError(f"{MonitorEnv.RUNTIME_CONFIG} is missing 'config'")
    if payload.get("version") != _RUNTIME_CONFIG_VERSION:
        raise RuntimeConfigError(
            f"unsupported {MonitorEnv.RUNTIME_CONFIG} version "
            f"{payload.get('version')!r}; expected {_RUNTIME_CONFIG_VERSION}"
        )
    value = payload["config"]
    if payload.get("digest") != digest_runtime_config(value):
        raise RuntimeConfigError(f"{MonitorEnv.RUNTIME_CONFIG} digest mismatch")
    unsupported = set(value) - _SUPPORTED_KEYS
    if unsupported:
        raise RuntimeConfigError(
            f"{MonitorEnv.RUNTIME_CONFIG} has unsupported keys: "
            + ", ".join(sorted(unsupported))
        )
    if not _is_complete_monitor_config(value):
        raise RuntimeConfigError(
            f"{MonitorEnv.RUNTIME_CONFIG} must contain a complete monitor config"
        )
    config = OmegaConf.create(value)
    if str(OmegaConf.select(config, "server.backend") or "").strip() not in {
        MonitorBackend.RAY,
        MonitorBackend.PUSH,
    }:
        raise RuntimeConfigError(f"unsupported monitor backend in {MonitorEnv.RUNTIME_CONFIG}")
    return config


def runtime_config_env(serialized: str) -> dict[str, str]:
    """Return the Ray runtime_env entry carrying a serialized monitor config."""
    if not isinstance(serialized, str) or not serialized.strip():
        raise RuntimeConfigError("serialized runtime config must be non-empty")
    return {MonitorEnv.RUNTIME_CONFIG: serialized}


def runtime_config_from_env() -> DictConfig | None:
    """Read and validate the runtime config environment variable, if present."""
    serialized = os.environ.get(MonitorEnv.RUNTIME_CONFIG, "").strip()
    return deserialize_runtime_config(serialized) if serialized else None
